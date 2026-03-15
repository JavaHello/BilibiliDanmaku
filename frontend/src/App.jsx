import { useEffect, useState } from "react";
import {
  downloadModel,
  fetchClusters,
  fetchLocalModels,
  fetchMessages,
  fetchOverview,
  fetchSentiment,
  fetchTagConfig,
  fetchTimeline,
  fetchTopQuestions,
  openRealtimeAnalysisStream,
  updateTagConfig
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
  limit: 200,
  tokenizer_path: "",
  model_path: "",
  cluster_k: 8,
  cluster_samples: 3,
  cluster_max_len: 32,
  hf_repo_id: "",
  hf_revision: "main",
  hf_model_file: "model.onnx",
  hf_tokenizer_file: "tokenizer.json"
};

const recommendedModels = [
  {
    name: "bge-small-zh-v1.5",
    repo_id: "Xenova/bge-small-zh-v1.5",
    revision: "main",
    model_file: "onnx/model.onnx",
    tokenizer_file: "tokenizer.json",
    description: "中文优先，体积较小，适合先验证聚类链路。"
  },
  {
    name: "bge-base-zh-v1.5",
    repo_id: "Xenova/bge-base-zh-v1.5",
    revision: "main",
    model_file: "onnx/model.onnx",
    tokenizer_file: "tokenizer.json",
    description: "中文效果和容量更均衡，适合常规分析。"
  },
  {
    name: "bge-large-zh-v1.5",
    repo_id: "Xenova/bge-large-zh-v1.5",
    revision: "main",
    model_file: "onnx/model.onnx",
    tokenizer_file: "tokenizer.json",
    description: "中文表达能力更强，但模型更大，CPU 更慢。"
  },
  {
    name: "text2vec-base-chinese",
    repo_id: "shibing624/text2vec-base-chinese",
    revision: "main",
    model_file: "onnx/model_O4.onnx",
    tokenizer_file: "onnx/tokenizer.json",
    description: "常见中文 embedding 模型，仓库内提供多个 ONNX 版本。"
  }
];

function formatTime(ts) {
  if (!ts) return "-";
  return new Date(Number(ts)).toLocaleString("zh-CN", { hour12: false });
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function normalizeExcludeKeywords(value) {
  return value
    .split(/\r?\n|,/)
    .map((item) => item.trim())
    .filter(Boolean)
    .join(",");
}

function normalizedFilters(filters) {
  return {
    ...filters,
    exclude_keywords: normalizeExcludeKeywords(filters.exclude_keywords)
  };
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
  const [clusters, setClusters] = useState(null);
  const [messages, setMessages] = useState([]);
  const [localModels, setLocalModels] = useState([]);
  const [loading, setLoading] = useState(false);
  const [modelDownloading, setModelDownloading] = useState(false);
  const [tagConfigText, setTagConfigText] = useState("");
  const [tagConfigLoading, setTagConfigLoading] = useState(false);
  const [tagConfigSaving, setTagConfigSaving] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [streamInfo, setStreamInfo] = useState(null);
  const [error, setError] = useState("");

  async function load() {
    const apiFilters = normalizedFilters(filters);
    setLoading(true);
    setError("");
    try {
      if (page === "overview") {
        const [overviewData, questionData, sentimentData] = await Promise.all([
          fetchOverview(apiFilters),
          fetchTopQuestions(apiFilters),
          fetchSentiment(apiFilters)
        ]);
        setOverview(overviewData);
        setQuestions(questionData);
        setSentiment(sentimentData);
        return;
      }

      if (page === "timeline") {
        const timelineData = await fetchTimeline(apiFilters);
        setTimeline(timelineData);
        return;
      }

      if (page === "messages") {
        const messagePageSize = Math.max(Number(filters.limit) || 20, 1);
        const messageOffset = (messagePage - 1) * messagePageSize;
        const messageData = await fetchMessages({
          ...apiFilters,
          limit: messagePageSize + 1,
          offset: messageOffset
        });
        setMessages(messageData.slice(0, messagePageSize));
        setMessageHasNextPage(messageData.length > messagePageSize);
        return;
      }

      if (page === "model") {
        const [modelsData, clusterData] = await Promise.all([
          fetchLocalModels(),
          filters.tokenizer_path && filters.model_path
            ? fetchClusters({
                ...apiFilters,
                k: apiFilters.cluster_k,
                samples: apiFilters.cluster_samples,
                max_len: apiFilters.cluster_max_len
              })
            : Promise.resolve(null)
        ]);
        setLocalModels(modelsData);
        setClusters(clusterData);
        return;
      }

      if (page === "tags") {
        const config = await fetchTagConfig();
        setTagConfigText(JSON.stringify(config, null, 2));
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    setMessagePage(1);
  }, [filters.room_id, filters.query, filters.exclude_keywords, filters.start_ts, filters.end_ts, filters.limit]);

  useEffect(() => {
    if (page === "messages") {
      load();
    }
  }, [messagePage]);

  useEffect(() => {
    load();
  }, [page]);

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
        exclude_keywords: normalizeExcludeKeywords(filters.exclude_keywords),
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

  async function refreshLocalModels() {
    try {
      setLoading(true);
      const items = await fetchLocalModels();
      setLocalModels(items);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function refreshTagConfig() {
    setTagConfigLoading(true);
    setError("");
    try {
      const config = await fetchTagConfig();
      setTagConfigText(JSON.stringify(config, null, 2));
    } catch (err) {
      setError(err.message);
    } finally {
      setTagConfigLoading(false);
    }
  }

  async function handleSaveTagConfig() {
    setTagConfigSaving(true);
    setError("");
    try {
      const payload = JSON.parse(tagConfigText);
      await updateTagConfig(payload);
      await refreshTagConfig();
    } catch (err) {
      setError(err.message);
    } finally {
      setTagConfigSaving(false);
    }
  }

  async function handleDownloadModel() {
    setModelDownloading(true);
    setError("");
    try {
      const item = await downloadModel({
        repo_id: filters.hf_repo_id,
        revision: filters.hf_revision,
        model_file: filters.hf_model_file,
        tokenizer_file: filters.hf_tokenizer_file
      });
      await refreshLocalModels();
      setFilters((current) => ({
        ...current,
        tokenizer_path: item.tokenizer_path,
        model_path: item.model_path
      }));
      if (page === "model") {
        await load();
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setModelDownloading(false);
    }
  }

  function selectLocalModel(item) {
    setFilters((current) => ({
      ...current,
      tokenizer_path: item.tokenizer_path,
      model_path: item.model_path
    }));
  }

  function applyRecommendedModel(item) {
    setFilters((current) => ({
      ...current,
      hf_repo_id: item.repo_id,
      hf_revision: item.revision,
      hf_model_file: item.model_file,
      hf_tokenizer_file: item.tokenizer_file
    }));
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
                : page === "model"
                  ? "模型分析页面"
                  : page === "tags"
                    ? "标签配置页面"
                  : "弹幕明细页面"}
          </h1>
          <p className="subtitle">
            {page === "overview"
              ? "聚合用户最关注的问题，观察情绪倾向，并支持实时规则分析。"
              : page === "timeline"
                ? "按时间查看弹幕密度、问题波峰和情绪变化。"
                : page === "model"
                  ? "基于 ONNX embedding 的语义聚类页面，查看弹幕簇、关键词和样本近邻。"
                  : page === "tags"
                    ? "编辑规则标签 JSON 配置，保存后分析接口会读取最新配置。"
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
              className={page === "model" ? "tab-button active" : "tab-button"}
              onClick={() => setPage("model")}
            >
              模型分析
            </button>
            <button
              className={page === "tags" ? "tab-button active" : "tab-button"}
              onClick={() => setPage("tags")}
            >
              标签配置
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
          <textarea
            value={filters.exclude_keywords}
            onChange={(e) => setFilters({ ...filters, exclude_keywords: e.target.value })}
            placeholder={"每行一个关键词，支持换行或逗号分隔\n例如：抽奖\n复读\n送礼"}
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
        <label>
          Tokenizer 路径
          <input
            value={filters.tokenizer_path}
            onChange={(e) => setFilters({ ...filters, tokenizer_path: e.target.value })}
            placeholder="/path/to/tokenizer.json"
          />
        </label>
        <label>
          ONNX 模型路径
          <input
            value={filters.model_path}
            onChange={(e) => setFilters({ ...filters, model_path: e.target.value })}
            placeholder="/path/to/model.onnx"
          />
        </label>
        <label>
          聚类数 K
          <input
            type="number"
            value={filters.cluster_k}
            onChange={(e) => setFilters({ ...filters, cluster_k: e.target.value })}
          />
        </label>
        <label>
          聚类样本数
          <input
            type="number"
            value={filters.cluster_samples}
            onChange={(e) => setFilters({ ...filters, cluster_samples: e.target.value })}
          />
        </label>
        <label>
          Embedding Max Len
          <input
            type="number"
            value={filters.cluster_max_len}
            onChange={(e) => setFilters({ ...filters, cluster_max_len: e.target.value })}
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
      ) : page === "model" ? (
        <section className="content-grid single-focus">
          <article className="panel">
            <div className="panel-header">
              <h2>模型下载与选择</h2>
              <span>{localModels.length} 个本地模型</span>
            </div>
            <div className="recommend-list">
              {recommendedModels.map((item) => (
                <div className="recommend-card" key={item.repo_id}>
                  <div>
                    <h3>{item.name}</h3>
                    <div className="meta">
                      <span>{item.repo_id}</span>
                      <span>{item.model_file}</span>
                    </div>
                    <p className="path-text">{item.description}</p>
                  </div>
                  <button className="secondary-button" onClick={() => applyRecommendedModel(item)}>
                    使用推荐配置
                  </button>
                </div>
              ))}
            </div>
            <div className="model-hub-grid">
              <div className="model-download-form">
                <label>
                  Hugging Face Repo
                  <input
                    value={filters.hf_repo_id}
                    onChange={(e) => setFilters({ ...filters, hf_repo_id: e.target.value })}
                    placeholder="如 sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                  />
                </label>
                <label>
                  Revision
                  <input
                    value={filters.hf_revision}
                    onChange={(e) => setFilters({ ...filters, hf_revision: e.target.value })}
                    placeholder="main"
                  />
                </label>
                <label>
                  ONNX 文件
                  <input
                    value={filters.hf_model_file}
                    onChange={(e) => setFilters({ ...filters, hf_model_file: e.target.value })}
                    placeholder="onnx/model.onnx"
                  />
                </label>
                <label>
                  Tokenizer 文件
                  <input
                    value={filters.hf_tokenizer_file}
                    onChange={(e) => setFilters({ ...filters, hf_tokenizer_file: e.target.value })}
                    placeholder="tokenizer.json"
                  />
                </label>
                <div className="action-row">
                  <button
                    className="primary-button"
                    onClick={handleDownloadModel}
                    disabled={modelDownloading || !filters.hf_repo_id}
                  >
                    {modelDownloading ? "下载中..." : "下载到本地"}
                  </button>
                  <button className="secondary-button" onClick={refreshLocalModels}>
                    刷新本地列表
                  </button>
                </div>
              </div>
              <div className="local-models">
                {localModels.length ? (
                  localModels.map((item) => (
                    <div className="local-model-item" key={`${item.repo_id}-${item.revision}-${item.downloaded_at}`}>
                      <div>
                        <h3>{item.repo_id}</h3>
                        <div className="meta">
                          <span>{item.revision}</span>
                          <span>{formatTime(item.downloaded_at)}</span>
                        </div>
                        <p className="path-text">{item.model_path}</p>
                        <p className="path-text">{item.tokenizer_path}</p>
                      </div>
                      <button className="secondary-button" onClick={() => selectLocalModel(item)}>
                        使用这组模型
                      </button>
                    </div>
                  ))
                ) : (
                  <div className="empty-state">
                    <p>还没有本地模型。下载后会自动写入本地目录，并可直接选择。</p>
                  </div>
                )}
              </div>
            </div>
          </article>
          <article className="panel">
            <div className="panel-header">
              <h2>ONNX 语义分析</h2>
              <span>
                {clusters
                  ? `${clusters.cluster_count} 个簇 / ${clusters.embedded_messages} 条 embedding / ${clusters.embedding_dim} 维`
                  : "填写模型路径后可用"}
              </span>
            </div>
            {clusters ? (
              <div className="cluster-list">
                {clusters.clusters.map((cluster) => (
                  <div className="cluster-card" key={cluster.cluster_id}>
                    <div className="cluster-summary">
                      <div>
                        <span className="rank">Cluster #{cluster.cluster_id + 1}</span>
                        <h3>{cluster.size} 条近邻弹幕</h3>
                      </div>
                      <div className="meta">
                        <span>主导情绪 {cluster.dominant_sentiment}</span>
                        <span>问题占比 {percent(cluster.question_ratio)}</span>
                      </div>
                    </div>
                    <div className="cluster-grid">
                      <div>
                        <p className="cluster-label">关键词</p>
                        <div className="token-row">
                          {cluster.top_keywords.map((item) => (
                            <span className="token-chip" key={`${cluster.cluster_id}-${item.keyword}`}>
                              {item.keyword} x {item.count}
                            </span>
                          ))}
                        </div>
                      </div>
                      <div>
                        <p className="cluster-label">问题标签</p>
                        <div className="token-row">
                          {(cluster.top_question_labels.length
                            ? cluster.top_question_labels
                            : [{ keyword: "none", count: 0 }]).map((item) => (
                            <span className="token-chip subtle" key={`${cluster.cluster_id}-${item.keyword}-label`}>
                              {item.keyword}
                              {item.count ? ` x ${item.count}` : ""}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                    <div className="sample-list">
                      {cluster.samples.map((sample) => (
                        <div className="sample-item" key={sample.message_id}>
                          <div className="message-meta">
                            <span>{sample.username}</span>
                            <span>{formatTime(sample.sent_at)}</span>
                            <span>dist {sample.distance.toFixed(3)}</span>
                            <span>{sample.tag.sentiment}</span>
                            {sample.tag.question_labels.map((label) => (
                              <span className="tag-pill" key={`${sample.message_id}-${label}`}>{label}</span>
                            ))}
                          </div>
                          <p>{sample.content}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                <p>输入 `tokenizer.json` 和 ONNX 模型路径后，模型分析页会展示 embedding 聚类、关键词和样本弹幕。</p>
              </div>
            )}
          </article>
        </section>
      ) : page === "tags" ? (
        <section className="content-grid single-focus">
          <article className="panel">
            <div className="panel-header">
              <h2>标签规则 JSON</h2>
              <span>{tagConfigLoading ? "加载中..." : "启动时自动生成默认配置"}</span>
            </div>
            <div className="config-editor">
              <p className="path-text">
                可配置正向词、负向词、问题提示词、问题前缀和问题标签规则。保存后首页、时间轴、模型分析会直接使用新配置。
              </p>
              <textarea
                className="json-editor"
                value={tagConfigText}
                onChange={(e) => setTagConfigText(e.target.value)}
                spellCheck={false}
                placeholder="标签配置 JSON"
              />
              <div className="action-row">
                <button className="primary-button" onClick={handleSaveTagConfig} disabled={tagConfigSaving}>
                  {tagConfigSaving ? "保存中..." : "保存配置"}
                </button>
                <button className="secondary-button" onClick={refreshTagConfig}>
                  重新加载
                </button>
              </div>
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
