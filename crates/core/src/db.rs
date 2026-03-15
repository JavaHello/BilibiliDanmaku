use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};

use crate::models::{DanmakuRecord, MessageFilter, MessageRecord, SearchResult};

pub fn open_database(path: &Path) -> Result<Connection> {
    let conn = Connection::open(path)
        .with_context(|| format!("failed to open sqlite database: {}", path.display()))?;
    init_schema(&conn)?;
    Ok(conn)
}

pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        r#"
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            room_id INTEGER NOT NULL,
            real_room_id INTEGER NOT NULL,
            uid INTEGER,
            username TEXT NOT NULL,
            medal_name TEXT,
            medal_level INTEGER,
            content TEXT NOT NULL,
            message_type TEXT NOT NULL,
            sent_at INTEGER NOT NULL,
            raw_json TEXT NOT NULL,
            created_at INTEGER NOT NULL DEFAULT (unixepoch())
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(
            content,
            username,
            content='messages',
            content_rowid='id',
            tokenize='unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
            INSERT INTO message_fts(rowid, content, username)
            VALUES (new.id, new.content, new.username);
        END;

        CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
            INSERT INTO message_fts(message_fts, rowid, content, username)
            VALUES ('delete', old.id, old.content, old.username);
        END;

        CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
            INSERT INTO message_fts(message_fts, rowid, content, username)
            VALUES ('delete', old.id, old.content, old.username);
            INSERT INTO message_fts(rowid, content, username)
            VALUES (new.id, new.content, new.username);
        END;

        CREATE INDEX IF NOT EXISTS idx_messages_room_sent_at
            ON messages(room_id, sent_at DESC);

        CREATE INDEX IF NOT EXISTS idx_messages_real_room_sent_at
            ON messages(real_room_id, sent_at DESC);

        CREATE INDEX IF NOT EXISTS idx_messages_uid_sent_at
            ON messages(uid, sent_at DESC);

        CREATE TABLE IF NOT EXISTS message_embeddings (
            message_id INTEGER NOT NULL,
            model_key TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding_blob BLOB NOT NULL,
            created_at INTEGER NOT NULL DEFAULT (unixepoch()),
            PRIMARY KEY (message_id, model_key),
            FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_message_embeddings_model_key
            ON message_embeddings(model_key);
        "#,
    )?;

    let has_rows = conn
        .query_row("SELECT 1 FROM message_fts LIMIT 1", [], |_| Ok(()))
        .optional()?
        .is_some();
    if !has_rows {
        conn.execute(
            "INSERT INTO message_fts(message_fts) VALUES ('rebuild')",
            [],
        )?;
    }

    Ok(())
}

pub fn get_cached_embedding(
    conn: &Connection,
    message_id: i64,
    model_key: &str,
) -> Result<Option<Vec<f32>>> {
    let blob = conn
        .query_row(
            r#"
            SELECT embedding_blob
            FROM message_embeddings
            WHERE message_id = ?1 AND model_key = ?2
            "#,
            params![message_id, model_key],
            |row| row.get::<_, Vec<u8>>(0),
        )
        .optional()?;

    blob.map(decode_embedding_blob).transpose()
}

pub fn upsert_cached_embedding(
    conn: &Connection,
    message_id: i64,
    model_key: &str,
    embedding: &[f32],
) -> Result<()> {
    conn.execute(
        r#"
        INSERT INTO message_embeddings (message_id, model_key, embedding_dim, embedding_blob)
        VALUES (?1, ?2, ?3, ?4)
        ON CONFLICT(message_id, model_key) DO UPDATE SET
            embedding_dim = excluded.embedding_dim,
            embedding_blob = excluded.embedding_blob
        "#,
        params![
            message_id,
            model_key,
            embedding.len() as i64,
            encode_embedding_blob(embedding),
        ],
    )?;
    Ok(())
}

pub fn insert_message(conn: &Connection, message: &DanmakuRecord) -> Result<()> {
    conn.execute(
        r#"
        INSERT INTO messages (
            room_id, real_room_id, uid, username, medal_name, medal_level, content,
            message_type, sent_at, raw_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        "#,
        params![
            message.room_id,
            message.real_room_id,
            message.uid,
            message.username,
            message.medal_name,
            message.medal_level,
            message.content,
            message.message_type,
            message.sent_at,
            message.raw_json,
        ],
    )?;
    Ok(())
}

pub fn search_messages(
    conn: &Connection,
    query: &str,
    room_id: Option<i64>,
    username: Option<&str>,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let sql = r#"
        SELECT
            m.id,
            m.room_id,
            m.real_room_id,
            m.sent_at,
            m.username,
            m.content,
            bm25(message_fts, 10.0, 3.0) AS rank
        FROM message_fts
        JOIN messages m ON m.id = message_fts.rowid
        WHERE message_fts MATCH ?1
          AND (?2 IS NULL OR m.room_id = ?2 OR m.real_room_id = ?2)
          AND (?3 IS NULL OR m.username = ?3)
        ORDER BY rank, m.sent_at DESC
        LIMIT ?4
    "#;

    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(params![query, room_id, username, limit as i64], |row| {
        Ok(SearchResult {
            id: row.get(0)?,
            room_id: row.get(1)?,
            real_room_id: row.get(2)?,
            sent_at: row.get(3)?,
            username: row.get(4)?,
            content: row.get(5)?,
            rank: row.get(6)?,
        })
    })?;

    let results = rows
        .collect::<rusqlite::Result<Vec<_>>>()
        .context("failed to collect search results")?;
    if !results.is_empty() {
        return Ok(results);
    }

    let like = format!("%{query}%");
    let sql = r#"
        SELECT id, room_id, real_room_id, sent_at, username, content, 0.0
        FROM messages
        WHERE content LIKE ?1
          AND (?2 IS NULL OR room_id = ?2 OR real_room_id = ?2)
          AND (?3 IS NULL OR username = ?3)
        ORDER BY sent_at DESC, id DESC
        LIMIT ?4
    "#;
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(params![like, room_id, username, limit as i64], |row| {
        Ok(SearchResult {
            id: row.get(0)?,
            room_id: row.get(1)?,
            real_room_id: row.get(2)?,
            sent_at: row.get(3)?,
            username: row.get(4)?,
            content: row.get(5)?,
            rank: row.get(6)?,
        })
    })?;

    rows.collect::<rusqlite::Result<Vec<_>>>()
        .context("failed to collect LIKE search results")
}

pub fn recent_messages(
    conn: &Connection,
    room_id: Option<i64>,
    limit: usize,
) -> Result<Vec<SearchResult>> {
    let sql = r#"
        SELECT id, room_id, real_room_id, sent_at, username, content, 0.0
        FROM messages
        WHERE (?1 IS NULL OR room_id = ?1 OR real_room_id = ?1)
        ORDER BY sent_at DESC, id DESC
        LIMIT ?2
    "#;
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(params![room_id, limit as i64], |row| {
        Ok(SearchResult {
            id: row.get(0)?,
            room_id: row.get(1)?,
            real_room_id: row.get(2)?,
            sent_at: row.get(3)?,
            username: row.get(4)?,
            content: row.get(5)?,
            rank: row.get(6)?,
        })
    })?;

    rows.collect::<rusqlite::Result<Vec<_>>>()
        .context("failed to collect recent messages")
}

pub fn list_messages(conn: &Connection, filter: &MessageFilter) -> Result<Vec<MessageRecord>> {
    let excluded = parse_excluded_keywords(filter.exclude_keywords.as_deref());
    let limit = filter.limit.unwrap_or(100);
    let offset = filter.offset.unwrap_or(0);

    if let Some(query) = filter.query.as_deref() {
        let search_limit = limit.saturating_add(offset);
        let ids = search_messages(
            conn,
            query,
            filter.room_id,
            filter.username.as_deref(),
            search_limit.max(1),
        )?
        .into_iter()
        .filter(|row| !contains_excluded_keyword(&row.content, &excluded))
        .skip(offset)
        .take(limit)
        .map(|row| row.id)
        .collect::<Vec<_>>();

        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let sql = format!(
            "SELECT id, room_id, real_room_id, uid, username, medal_name, medal_level, content, message_type, sent_at, raw_json
             FROM messages
             WHERE id IN ({})
             ORDER BY sent_at DESC, id DESC",
            vec!["?"; ids.len()].join(", ")
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(ids.iter()), map_message_row)?;
        let rows = rows
            .collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to collect searched messages")?;
        return Ok(apply_excluded_keywords(rows, &excluded));
    }

    let limit = limit as i64;
    let offset = offset as i64;
    let start_ts = filter.start_ts.map(normalize_input_ts);
    let end_ts = filter.end_ts.map(normalize_input_ts);

    let sql = r#"
        SELECT id, room_id, real_room_id, uid, username, medal_name, medal_level, content, message_type, sent_at, raw_json
        FROM messages
        WHERE (?1 IS NULL OR room_id = ?1 OR real_room_id = ?1)
          AND (?2 IS NULL OR username = ?2)
          AND (?3 IS NULL OR sent_at >= ?3)
          AND (?4 IS NULL OR sent_at <= ?4)
        ORDER BY sent_at DESC, id DESC
        LIMIT ?5 OFFSET ?6
    "#;
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map(
        params![
            filter.room_id,
            filter.username.as_deref(),
            start_ts,
            end_ts,
            limit,
            offset
        ],
        map_message_row,
    )?;

    let rows = rows
        .collect::<rusqlite::Result<Vec<_>>>()
        .context("failed to collect messages")?;
    Ok(apply_excluded_keywords(rows, &excluded))
}

fn map_message_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<MessageRecord> {
    Ok(MessageRecord {
        id: row.get(0)?,
        room_id: row.get(1)?,
        real_room_id: row.get(2)?,
        uid: row.get(3)?,
        username: row.get(4)?,
        medal_name: row.get(5)?,
        medal_level: row.get(6)?,
        content: row.get(7)?,
        message_type: row.get(8)?,
        sent_at: row.get(9)?,
        raw_json: row.get(10)?,
    })
}

fn normalize_input_ts(ts: i64) -> i64 {
    if ts < 1_000_000_000_000 {
        ts * 1000
    } else {
        ts
    }
}

fn parse_excluded_keywords(raw: Option<&str>) -> Vec<String> {
    raw.unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| part.to_lowercase())
        .collect()
}

fn contains_excluded_keyword(content: &str, excluded: &[String]) -> bool {
    if excluded.is_empty() {
        return false;
    }
    let content = content.to_lowercase();
    excluded.iter().any(|keyword| content.contains(keyword))
}

fn apply_excluded_keywords(rows: Vec<MessageRecord>, excluded: &[String]) -> Vec<MessageRecord> {
    if excluded.is_empty() {
        return rows;
    }
    rows.into_iter()
        .filter(|row| !contains_excluded_keyword(&row.content, excluded))
        .collect()
}

fn encode_embedding_blob(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.len() * 4);
    for value in embedding {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn decode_embedding_blob(blob: Vec<u8>) -> Result<Vec<f32>> {
    if blob.len() % 4 != 0 {
        anyhow::bail!("invalid embedding blob length {}", blob.len());
    }

    Ok(blob
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed(conn: &Connection, content: &str) {
        insert_message(
            conn,
            &DanmakuRecord {
                room_id: 1,
                real_room_id: 1001,
                uid: Some(2),
                username: "alice".into(),
                medal_name: None,
                medal_level: None,
                content: content.into(),
                message_type: "danmaku".into(),
                sent_at: 1_773_546_787_199,
                raw_json: "{}".into(),
            },
        )
        .expect("insert");
    }

    #[test]
    fn fts_search_returns_inserted_rows() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_schema(&conn).expect("create schema");
        seed(&conn, "hello bilibili");

        let results = search_messages(&conn, "bilibili", Some(1), None, 10).expect("search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].username, "alice");
    }

    #[test]
    fn chinese_search_falls_back_to_like() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_schema(&conn).expect("create schema");
        seed(&conn, "陈皮普洱送钛杯");

        let results = search_messages(&conn, "普洱", Some(1), None, 10).expect("search");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].content, "陈皮普洱送钛杯");
    }

    #[test]
    fn list_messages_supports_excluded_keywords() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_schema(&conn).expect("create schema");
        seed(&conn, "陈皮普洱送钛杯");
        seed(&conn, "这是哪一年的普洱呀");

        let rows = list_messages(
            &conn,
            &MessageFilter {
                room_id: Some(1),
                exclude_keywords: Some("送钛杯".into()),
                limit: Some(10),
                ..MessageFilter::default()
            },
        )
        .expect("list messages");

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].content, "这是哪一年的普洱呀");
    }

    #[test]
    fn list_messages_supports_offset_when_searching() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_schema(&conn).expect("create schema");
        seed(&conn, "普洱 A");
        seed(&conn, "普洱 B");
        seed(&conn, "普洱 C");

        let rows = list_messages(
            &conn,
            &MessageFilter {
                room_id: Some(1),
                query: Some("普洱".into()),
                limit: Some(1),
                offset: Some(1),
                ..MessageFilter::default()
            },
        )
        .expect("list messages");

        assert_eq!(rows.len(), 1);
    }

    #[test]
    fn embedding_cache_roundtrip_works() {
        let conn = Connection::open_in_memory().expect("open in-memory db");
        init_schema(&conn).expect("create schema");
        seed(&conn, "普洱 A");

        upsert_cached_embedding(&conn, 1, "model-key", &[0.1, 0.2, 0.3]).expect("cache");
        let embedding = get_cached_embedding(&conn, 1, "model-key")
            .expect("read cache")
            .expect("cached row");

        assert_eq!(embedding.len(), 3);
        assert!((embedding[0] - 0.1).abs() < 1e-6);
    }
}
