import { useEffect, useState } from "react";
import {
  fetchMessages,
  fetchOverview,
  fetchSentiment,
  fetchTimeline,
  fetchTopQuestions,
  openRealtimeAnalysisStream
} from "./api";

const initialFilters = {
  room_id: "",
  query: "",
  exclude_keywords: "",
  start_ts: "",
  end_ts: "",
  bucket_secs: 300,
  realtime_window_secs: 300,
  realtime_interval_secs: 5,
  limit: 200
};

function formatTime(ts) {
  if (!ts) return "-";
  return new Date(Number(ts)).toLocaleString("zh-CN", { hour12: false });
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

export default function App() {
  const [filters, setFilters] = useState(initialFilters);
  const [page, setPage] = useState("overview");
  const [messagePage, setMessagePage] = useState(1);
  const [messageHasNextPage, setMessageHasNextPage] = useState(false);
  const [overview, setOverview] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [sentiment, setSentiment] = useState(null);
  const [timeline, setTimeline] = useState([]);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [streamInfo, setStreamInfo] = useState(null);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const messagePageSize = Math.max(Number(filters.limit) || 20, 1);
      const messageOffset = (messagePage - 1) * messagePageSize;
      const [overviewData, messageData, questionData, sentimentData, timelineData] =
        await Promise.all([
          fetchOverview(filters),
          fetchMessages({
            ...filters,
            limit: messagePageSize + 1,
            offset: messageOffset
          }),
          fetchTopQuestions(filters),
          fetchSentiment(filters),
          fetchTimeline(filters)
        ]);
      setOverview(overviewData);
      setMessages(messageData.slice(0, messagePageSize));
      setMessageHasNextPage(messageData.length > messagePageSize);
      setQuestions(questionData);
      setSentiment(sentimentData);
      setTimeline(timelineData);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  useEffect(() => {
    setMessagePage(1);
  }, [filters.room_id, filters.query, filters.exclude_keywords, filters.start_ts, filters.end_ts, filters.limit]);

  useEffect(() => {
    load();
  }, [messagePage]);

  useEffect(() => {
    return () => {
      if (window.__biliRealtimeSource) {
        window.__biliRealtimeSource.close();
        window.__biliRealtimeSource = null;
      }
    };
  }, []);

  function toggleRealtime() {
    if (streaming) {
      if (window.__biliRealtimeSource) {
        window.__biliRealtimeSource.close();
        window.__biliRealtimeSource = null;
      }
      setStreaming(false);
      setStreamInfo(null);
      return;
    }

    setError("");
    const source = openRealtimeAnalysisStream(
      {
        room_id: filters.room_id,
        query: filters.query,
        exclude_keywords: filters.exclude_keywords,
        bucket_secs: filters.bucket_secs,
        window_secs: filters.realtime_window_secs,
        interval_secs: filters.realtime_interval_secs,
        limit: filters.limit
      },
      {
        onAnalysis: (frame) => {
          setOverview(frame.overview);
          setQuestions(frame.overview.top_questions);
          setSentiment(frame.overview.sentiment);
          setTimeline(frame.overview.timeline);
          setStreamInfo(frame);
          setStreaming(true);
        },
        onError: () => {
          setError("实时分析连接已中断");
          setStreaming(false);
        }
      }
    );
    window.__biliRealtimeSource = source;
    setStreaming(true);
  }

  return (
    <main className="page-shell">
      <section className="hero">
        <div>
          <p className="eyebrow">Bilibili Live Intelligence</p>
          <h1>
            {page === "overview"
              ? "弹幕问题分析面板"
              : page === "timeline"
                ? "弹幕时间轴页面"
                : "弹幕明细页面"}
          </h1>
          <p className="subtitle">
            {page === "overview"
              ? "聚合用户最关注的问题，观察情绪倾向，并支持模糊搜索。"
              : page === "timeline"
                ? "按时间查看弹幕密度、问题波峰和情绪变化。"
                : "单独查看弹幕明细，按关键词、时间和排除词过滤。"}
          </p>
        </div>
        <div className="hero-actions">
          <nav className="page-tabs">
            <button
              className={page === "overview" ? "tab-button active" : "tab-button"}
              onClick={() => setPage("overview")}
            >
              分析首页
            </button>
            <button
              className={page === "timeline" ? "tab-button active" : "tab-button"}
              onClick={() => setPage("timeline")}
            >
              时间轴
            </button>
            <button
              className={page === "messages" ? "tab-button active" : "tab-button"}
              onClick={() => {
                setPage("messages");
                setMessagePage(1);
              }}
            >
              弹幕明细
            </button>
          </nav>
          <div className="action-row">
            <button className={streaming ? "secondary-button active" : "secondary-button"} onClick={toggleRealtime}>
              {streaming ? "停止实时分析" : "流式实时分析"}
            </button>
            <button className="primary-button" onClick={load} disabled={loading}>
              {loading ? "加载中..." : "刷新数据"}
            </button>
          </div>
        </div>
      </section>

      <section className="filters">
        <label>
          房间号
          <input
            value={filters.room_id}
            onChange={(e) => setFilters({ ...filters, room_id: e.target.value })}
            placeholder="如 30263297"
          />
        </label>
        <label>
          模糊搜索
          <input
            value={filters.query}
            onChange={(e) => setFilters({ ...filters, query: e.target.value })}
            placeholder="搜关键词或问题"
          />
        </label>
        <label>
          排除关键词
          <input
            value={filters.exclude_keywords}
            onChange={(e) => setFilters({ ...filters, exclude_keywords: e.target.value })}
            placeholder="多个用逗号分隔"
          />
        </label>
        <label>
          开始时间戳(ms)
          <input
            value={filters.start_ts}
            onChange={(e) => setFilters({ ...filters, start_ts: e.target.value })}
            placeholder="可留空"
          />
        </label>
        <label>
          结束时间戳(ms)
          <input
            value={filters.end_ts}
            onChange={(e) => setFilters({ ...filters, end_ts: e.target.value })}
            placeholder="可留空"
          />
        </label>
        <label>
          时间桶(秒)
          <input
            type="number"
            value={filters.bucket_secs}
            onChange={(e) => setFilters({ ...filters, bucket_secs: e.target.value })}
          />
        </label>
        <label>
          实时窗口(秒)
          <input
            type="number"
            value={filters.realtime_window_secs}
            onChange={(e) => setFilters({ ...filters, realtime_window_secs: e.target.value })}
          />
        </label>
        <label>
          推送间隔(秒)
          <input
            type="number"
            value={filters.realtime_interval_secs}
            onChange={(e) => setFilters({ ...filters, realtime_interval_secs: e.target.value })}
          />
        </label>
        <label>
          数量上限
          <input
            type="number"
            value={filters.limit}
            onChange={(e) => setFilters({ ...filters, limit: e.target.value })}
          />
        </label>
      </section>

      {error ? <section className="error-banner">{error}</section> : null}
      {streaming && streamInfo ? (
        <section className="stream-banner">
          实时分析中：窗口 {Math.floor((streamInfo.window_end - streamInfo.window_start) / 1000)} 秒，
          最近更新时间 {formatTime(streamInfo.generated_at)}
        </section>
      ) : null}

      {page === "overview" ? (
        <>
          <section className="dashboard-grid">
            <article className="panel stat-panel">
              <span>总弹幕数</span>
              <strong>{overview?.total_messages ?? 0}</strong>
            </article>
            <article className="panel stat-panel">
              <span>主导情绪</span>
              <strong>{sentiment?.dominant ?? "-"}</strong>
            </article>
            <article className="panel stat-panel">
              <span>正向占比</span>
              <strong>{sentiment ? percent(sentiment.positive_ratio) : "-"}</strong>
            </article>
            <article className="panel stat-panel">
              <span>负向占比</span>
              <strong>{sentiment ? percent(sentiment.negative_ratio) : "-"}</strong>
            </article>
          </section>

          <section className="content-grid">
            <article className="panel">
              <div className="panel-header">
                <h2>用户最关注的问题</h2>
                <span>Top 40</span>
              </div>
              <div className="question-list">
                {questions.map((item, index) => (
                  <div className="question-item" key={`${item.question}-${index}`}>
                    <div>
                      <span className="rank">#{index + 1}</span>
                      <h3>{item.question}</h3>
                    </div>
                    <div className="meta">
                      <span>{item.count} 条提及</span>
                      <span>{item.sample_users.join(" / ") || "-"}</span>
                      <span>{formatTime(item.latest_ts)}</span>
                    </div>
                  </div>
                ))}
              </div>
            </article>

            <article className="panel">
              <div className="panel-header">
                <h2>情绪分析</h2>
                <span>规则词典</span>
              </div>
              <div className="sentiment-grid">
                <div>
                  <p>正向 {sentiment?.positive ?? 0}</p>
                  <p>中性 {sentiment?.neutral ?? 0}</p>
                  <p>负向 {sentiment?.negative ?? 0}</p>
                </div>
                <div>
                  <p>正向词</p>
                  <ul>
                    {(sentiment?.top_positive_keywords ?? []).map((item) => (
                      <li key={item.keyword}>
                        {item.keyword} x {item.count}
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <p>负向词</p>
                  <ul>
                    {(sentiment?.top_negative_keywords ?? []).map((item) => (
                      <li key={item.keyword}>
                        {item.keyword} x {item.count}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </article>
          </section>

        </>
      ) : page === "timeline" ? (
        <section className="timeline-page">
          <article className="panel timeline-hero-panel">
            <div className="panel-header">
              <h2>时间轴</h2>
              <span>按时间桶聚合</span>
            </div>
            <div className="timeline-list large">
              {timeline.map((item) => (
                <div className="timeline-item large" key={item.bucket_start}>
                  <div className="timeline-summary">
                    <strong>{formatTime(item.bucket_start)}</strong>
                    <p>
                      {item.total_messages} 条弹幕 / {item.question_messages} 条问题
                    </p>
                  </div>
                  <div className="timeline-bars stacked">
                    <span
                      className="bar positive"
                      style={{ width: `${Math.max(item.positive_messages * 8, 8)}px` }}
                    />
                    <span
                      className="bar neutral"
                      style={{ width: `${Math.max(item.neutral_messages * 8, 8)}px` }}
                    />
                    <span
                      className="bar negative"
                      style={{ width: `${Math.max(item.negative_messages * 8, 8)}px` }}
                    />
                  </div>
                  <div className="timeline-metrics">
                    <span>正向 {item.positive_messages}</span>
                    <span>中性 {item.neutral_messages}</span>
                    <span>负向 {item.negative_messages}</span>
                  </div>
                </div>
              ))}
            </div>
          </article>
        </section>
      ) : (
        <section className="content-grid single-focus">
          <article className="panel">
            <div className="panel-header">
              <h2>弹幕明细</h2>
              <span>独立页面 / 模糊搜索 / 时间过滤</span>
            </div>
            <div className="pagination-toolbar">
              <span>第 {messagePage} 页</span>
              <div className="pagination-actions">
                <button
                  className="secondary-button"
                  onClick={() => setMessagePage((pageNo) => Math.max(pageNo - 1, 1))}
                  disabled={messagePage === 1}
                >
                  上一页
                </button>
                <button
                  className="secondary-button"
                  onClick={() => setMessagePage((pageNo) => pageNo + 1)}
                  disabled={!messageHasNextPage}
                >
                  下一页
                </button>
              </div>
            </div>
            <div className="message-list">
              {messages.map((message) => (
                <div className="message-item" key={message.id}>
                  <div className="message-meta">
                    <span>{formatTime(message.sent_at)}</span>
                    <span>房间 {message.room_id}</span>
                    <span>{message.username}</span>
                  </div>
                  <p>{message.content}</p>
                </div>
              ))}
            </div>
          </article>
        </section>
      )}
    </main>
  );
}
