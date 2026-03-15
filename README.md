# bili_danmaku_archiver

Rust 编写的 Bilibili 直播弹幕采集与分析系统，使用 SQLite + FTS5 存储与检索，后端接口基于 Axum，前端界面基于 React。

## 目录结构

- `crates/core/`：数据模型、SQLite、分析逻辑
- `crates/live/`：Bilibili 直播 websocket 采集
- `apps/cli/`：录制与命令行查询
- `apps/server/`：Axum HTTP 接口
- `frontend/`：React 控制台

这样 `bili_server` 不会链接直播采集依赖，`bili_cli` 也不会链接 Axum，编译后的二进制更小。

## 后端能力

- 持续录制 `DANMU_MSG`
- FTS5 + LIKE 回退的模糊搜索
- 按时间范围查看弹幕
- 用户最关注问题 Top 排行
- 基于规则词典的情绪分析
- 按时间桶聚合的弹幕时间轴

## 后端运行

录制弹幕：

```bash
cargo run -p bili_cli -- record --room-id 30263297 --db danmaku.db --print
```

命令行搜索：

```bash
cargo run -p bili_cli -- search "普洱" --db danmaku.db --room-id 30263297 --limit 20
```

启动 API 服务：

```bash
cargo run -p bili_server -- --db danmaku.db --addr 127.0.0.1:3000
```

## API

- `GET /api/messages`
- `GET /api/messages/timeline`
- `GET /api/analysis/overview`
- `GET /api/analysis/questions/top`
- `GET /api/analysis/sentiment`

常用参数：

- `room_id`
- `query`
- `exclude_keywords`：逗号分隔，例如 `复读,抽奖,送钛杯`
- `start_ts`
- `end_ts`
- `limit`
- `bucket_secs`

## 前端运行

```bash
cd frontend
npm install
npm run dev
```

前端开发服务器默认在 `5173`，并代理 `/api` 到 `127.0.0.1:3000`。

## 说明

- 当前分析模块采用纯 Rust 规则与词典实现，没有引入外部模型
- `sent_at` 统一按毫秒时间戳处理
- 首次构建需要本机能够下载 Rust / npm 依赖
