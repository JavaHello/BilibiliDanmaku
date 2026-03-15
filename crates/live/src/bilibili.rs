use std::collections::BTreeMap;
use std::io::Read;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use bili_core::models::DanmakuRecord;
use brotli::Decompressor;
use bytes::{Buf, BufMut, BytesMut};
use flate2::read::ZlibDecoder;
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::time::interval;
use tokio_tungstenite::{connect_async, tungstenite::protocol::Message};
use url::form_urlencoded;

const HEADER_LEN: usize = 16;
const OP_HEARTBEAT: u32 = 2;
const OP_HEARTBEAT_REPLY: u32 = 3;
const OP_MESSAGE: u32 = 5;
const OP_AUTH: u32 = 7;
const OP_AUTH_REPLY: u32 = 8;

#[derive(Debug, Clone)]
pub struct LiveRoom {
    pub display_room_id: i64,
    pub real_room_id: i64,
    pub token: String,
    pub websocket_url: String,
}

#[derive(Debug, Deserialize)]
struct ApiEnvelope<T> {
    code: i64,
    message: String,
    msg: Option<String>,
    data: Option<T>,
}

#[derive(Debug, Deserialize)]
struct RoomInitData {
    room_id: i64,
}

#[derive(Debug, Deserialize)]
struct DanmuInfoData {
    token: String,
    host_list: Vec<DanmuHost>,
}

#[derive(Debug, Deserialize)]
struct DanmuHost {
    host: String,
    wss_port: u16,
}

pub async fn resolve_room(client: &Client, room_id: i64) -> Result<LiveRoom> {
    let room_init: ApiEnvelope<RoomInitData> = client
        .get("https://api.live.bilibili.com/room/v1/Room/room_init")
        .query(&[("id", room_id)])
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("failed to decode room_init response")?;

    if room_init.code != 0 {
        bail!("room_init failed: {}", api_message(&room_init));
    }

    let real_room_id = room_init
        .data
        .ok_or_else(|| anyhow!("room_init missing data field"))?
        .room_id;
    let signed_query = sign_wbi_query(client, [("id", real_room_id), ("type", 0)]).await?;
    let danmu_info_text = client
        .get(format!(
            "https://api.live.bilibili.com/xlive/web-room/v1/index/getDanmuInfo?{}",
            signed_query
        ))
        .send()
        .await?
        .error_for_status()?
        .text()
        .await
        .context("failed to read getDanmuInfo response")?;
    let danmu_info: ApiEnvelope<DanmuInfoData> = serde_json::from_str(&danmu_info_text)
        .with_context(|| format!("failed to decode getDanmuInfo response: {danmu_info_text}"))?;

    if danmu_info.code != 0 {
        bail!("getDanmuInfo failed: {}", api_message(&danmu_info));
    }

    let danmu_info_data = danmu_info
        .data
        .ok_or_else(|| anyhow!("getDanmuInfo missing data field"))?;
    let token = danmu_info_data.token;
    let host = danmu_info_data
        .host_list
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("empty danmu host list"))?;
    let websocket_url = format!("wss://{}:{}/sub", host.host, host.wss_port);

    Ok(LiveRoom {
        display_room_id: room_id,
        real_room_id,
        token,
        websocket_url,
    })
}

pub async fn record_live<F>(room: LiveRoom, mut on_message: F) -> Result<()>
where
    F: FnMut(DanmakuRecord) -> Result<()>,
{
    let (mut socket, _) = connect_async(&room.websocket_url)
        .await
        .with_context(|| format!("failed to connect websocket: {}", room.websocket_url))?;

    let auth_payload = json!({
        "uid": 0,
        "roomid": room.real_room_id,
        "protover": 3,
        "platform": "web",
        "type": 2,
        "key": room.token,
    })
    .to_string();
    socket
        .send(Message::Binary(
            build_packet(OP_AUTH, auth_payload.as_bytes()).into(),
        ))
        .await?;

    let mut heartbeat = interval(Duration::from_secs(30));

    loop {
        tokio::select! {
            _ = heartbeat.tick() => {
                socket
                    .send(Message::Binary(build_packet(OP_HEARTBEAT, b"[object Object]").into()))
                    .await
                    .context("failed to send heartbeat")?;
            }
            frame = socket.next() => {
                match frame {
                    Some(Ok(Message::Binary(payload))) => {
                        for packet in decode_packets(&payload)? {
                            match packet.operation {
                                OP_AUTH_REPLY | OP_HEARTBEAT_REPLY => {}
                                OP_MESSAGE => {
                                    if let Some(record) = parse_danmaku(&room, &packet.body)? {
                                        on_message(record)?;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) => break,
                    Some(Ok(_)) => {}
                    Some(Err(err)) => return Err(err).context("websocket stream error"),
                    None => break,
                }
            }
            _ = tokio::signal::ctrl_c() => break,
        }
    }

    Ok(())
}

fn api_message<T>(resp: &ApiEnvelope<T>) -> String {
    if !resp.message.is_empty() {
        return resp.message.clone();
    }
    resp.msg
        .clone()
        .unwrap_or_else(|| "unknown api error".into())
}

async fn sign_wbi_query<const N: usize>(
    client: &Client,
    params: [(&str, i64); N],
) -> Result<String> {
    let wbi = fetch_wbi_keys(client).await?;
    let mut query = BTreeMap::new();
    for (key, value) in params {
        query.insert(key.to_string(), value.to_string());
    }
    query.insert("wts".into(), now_ts_ms().div_euclid(1000).to_string());

    let encoded = query
        .iter()
        .map(|(k, v)| {
            let clean = sanitize_wbi_value(v);
            format!(
                "{}={}",
                form_urlencoded::byte_serialize(k.as_bytes()).collect::<String>(),
                form_urlencoded::byte_serialize(clean.as_bytes()).collect::<String>()
            )
        })
        .collect::<Vec<_>>()
        .join("&");

    let w_rid = format!("{:x}", md5::compute(format!("{encoded}{}", wbi.mixin_key)));
    Ok(format!("{encoded}&w_rid={w_rid}"))
}

async fn fetch_wbi_keys(client: &Client) -> Result<WbiKeys> {
    let nav: ApiEnvelope<NavData> = client
        .get("https://api.bilibili.com/x/web-interface/nav")
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("failed to decode nav response")?;

    let nav_data = nav
        .data
        .ok_or_else(|| anyhow!("nav response missing data field"))?;
    let img_url = nav_data
        .wbi_img
        .img_url
        .rsplit('/')
        .next()
        .and_then(|s| s.split('.').next())
        .ok_or_else(|| anyhow!("failed to parse wbi img key"))?;
    let sub_url = nav_data
        .wbi_img
        .sub_url
        .rsplit('/')
        .next()
        .and_then(|s| s.split('.').next())
        .ok_or_else(|| anyhow!("failed to parse wbi sub key"))?;

    Ok(WbiKeys {
        mixin_key: mixin_key(&(img_url.to_owned() + sub_url)),
    })
}

#[derive(Debug, Deserialize)]
struct NavData {
    wbi_img: NavWbiImg,
}

#[derive(Debug, Deserialize)]
struct NavWbiImg {
    img_url: String,
    sub_url: String,
}

struct WbiKeys {
    mixin_key: String,
}

#[derive(Debug)]
struct Packet {
    operation: u32,
    body: Vec<u8>,
}

fn build_packet(operation: u32, body: &[u8]) -> Vec<u8> {
    let packet_len = HEADER_LEN + body.len();
    let mut buf = BytesMut::with_capacity(packet_len);
    buf.put_u32(packet_len as u32);
    buf.put_u16(HEADER_LEN as u16);
    buf.put_u16(1);
    buf.put_u32(operation);
    buf.put_u32(1);
    buf.extend_from_slice(body);
    buf.to_vec()
}

fn decode_packets(payload: &[u8]) -> Result<Vec<Packet>> {
    let mut packets = Vec::new();
    let mut cursor = payload;

    while cursor.remaining() >= HEADER_LEN {
        let packet_len = cursor.get_u32() as usize;
        let header_len = cursor.get_u16() as usize;
        let version = cursor.get_u16();
        let operation = cursor.get_u32();
        let _sequence = cursor.get_u32();

        if packet_len < header_len || header_len < HEADER_LEN {
            bail!("invalid packet header");
        }
        let body_len = packet_len - header_len;
        if cursor.remaining() < body_len {
            bail!("truncated packet body");
        }

        let body = cursor[..body_len].to_vec();
        cursor.advance(body_len);

        match version {
            0 | 1 => packets.push(Packet { operation, body }),
            2 => {
                let mut decoder = ZlibDecoder::new(body.as_slice());
                let mut decompressed = Vec::new();
                decoder.read_to_end(&mut decompressed)?;
                packets.extend(decode_packets(&decompressed)?);
            }
            3 => {
                let mut decoder = Decompressor::new(body.as_slice(), 4096);
                let mut decompressed = Vec::new();
                decoder.read_to_end(&mut decompressed)?;
                packets.extend(decode_packets(&decompressed)?);
            }
            _ => {}
        }
    }

    Ok(packets)
}

fn parse_danmaku(room: &LiveRoom, payload: &[u8]) -> Result<Option<DanmakuRecord>> {
    let value: Value = match serde_json::from_slice(payload) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };

    let cmd = value
        .get("cmd")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .split(':')
        .next()
        .unwrap_or_default();

    if cmd != "DANMU_MSG" {
        return Ok(None);
    }

    let info = value
        .get("info")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("missing danmaku info array"))?;

    let content = info
        .get(1)
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("missing danmaku content"))?
        .to_owned();

    let user = info.get(2).and_then(Value::as_array);
    let uid = user.and_then(|u| u.first()).and_then(Value::as_i64);
    let username = user
        .and_then(|u| u.get(1))
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_owned();

    let medal = info.get(3).and_then(Value::as_array);
    let medal_level = medal.and_then(|m| m.first()).and_then(Value::as_i64);
    let medal_name = medal
        .and_then(|m| m.get(1))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let sent_at = info
        .first()
        .and_then(Value::as_array)
        .and_then(|meta| meta.get(4))
        .and_then(Value::as_i64)
        .filter(|ts| *ts > 0)
        .unwrap_or_else(now_ts_ms);

    Ok(Some(DanmakuRecord {
        room_id: room.display_room_id,
        real_room_id: room.real_room_id,
        uid,
        username,
        medal_name,
        medal_level,
        content,
        message_type: "danmaku".into(),
        sent_at,
        raw_json: serde_json::to_string(&value)?,
    }))
}

fn sanitize_wbi_value(value: &str) -> String {
    value.chars().filter(|c| !"!'()*".contains(*c)).collect()
}

fn mixin_key(raw: &str) -> String {
    const MIXIN_KEY_ENC_TAB: [usize; 64] = [
        46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49, 33, 9, 42, 19,
        29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
        22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
    ];

    MIXIN_KEY_ENC_TAB
        .iter()
        .filter_map(|&idx| raw.as_bytes().get(idx).copied())
        .take(32)
        .map(char::from)
        .collect()
}

fn now_ts_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}
