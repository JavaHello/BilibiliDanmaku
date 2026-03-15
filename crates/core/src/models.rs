use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct DanmakuRecord {
    pub room_id: i64,
    pub real_room_id: i64,
    pub uid: Option<i64>,
    pub username: String,
    pub medal_name: Option<String>,
    pub medal_level: Option<i64>,
    pub content: String,
    pub message_type: String,
    pub sent_at: i64,
    pub raw_json: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessageRecord {
    pub id: i64,
    pub room_id: i64,
    pub real_room_id: i64,
    pub uid: Option<i64>,
    pub username: String,
    pub medal_name: Option<String>,
    pub medal_level: Option<i64>,
    pub content: String,
    pub message_type: String,
    pub sent_at: i64,
    pub raw_json: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub id: i64,
    pub room_id: i64,
    pub real_room_id: i64,
    pub sent_at: i64,
    pub username: String,
    pub content: String,
    pub rank: f64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct MessageFilter {
    pub room_id: Option<i64>,
    pub username: Option<String>,
    pub query: Option<String>,
    pub exclude_keywords: Option<String>,
    pub start_ts: Option<i64>,
    pub end_ts: Option<i64>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct QuestionInsight {
    pub question: String,
    pub count: usize,
    pub sample_users: Vec<String>,
    pub latest_ts: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SentimentBreakdown {
    pub positive: usize,
    pub neutral: usize,
    pub negative: usize,
    pub positive_ratio: f64,
    pub negative_ratio: f64,
    pub dominant: String,
    pub top_positive_keywords: Vec<KeywordCount>,
    pub top_negative_keywords: Vec<KeywordCount>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KeywordCount {
    pub keyword: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimelineBucket {
    pub bucket_start: i64,
    pub bucket_end: i64,
    pub total_messages: usize,
    pub positive_messages: usize,
    pub neutral_messages: usize,
    pub negative_messages: usize,
    pub question_messages: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnalysisOverview {
    pub total_messages: usize,
    pub top_questions: Vec<QuestionInsight>,
    pub sentiment: SentimentBreakdown,
    pub timeline: Vec<TimelineBucket>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessageTag {
    pub sentiment: String,
    pub is_question: bool,
    pub topic_id: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterMember {
    pub message_id: i64,
    pub username: String,
    pub content: String,
    pub sent_at: i64,
    pub distance: f32,
    pub tag: MessageTag,
}

#[derive(Debug, Clone, Serialize)]
pub struct TopicInsight {
    pub topic_id: usize,
    pub coverage: usize,
    pub keywords: Vec<KeywordCount>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterInsight {
    pub cluster_id: usize,
    pub size: usize,
    pub dominant_sentiment: String,
    pub question_ratio: f64,
    pub top_keywords: Vec<KeywordCount>,
    pub top_topics: Vec<TopicInsight>,
    pub samples: Vec<ClusterMember>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClusterOverview {
    pub total_messages: usize,
    pub embedded_messages: usize,
    pub embedding_dim: usize,
    pub cluster_count: usize,
    pub topic_count: usize,
    pub clusters: Vec<ClusterInsight>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RealtimeAnalysisFrame {
    pub generated_at: i64,
    pub window_start: i64,
    pub window_end: i64,
    pub overview: AnalysisOverview,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalModelEntry {
    pub repo_id: String,
    pub revision: String,
    pub model_path: String,
    pub tokenizer_path: String,
    pub downloaded_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionLabelRule {
    pub label: String,
    pub hints: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TagConfig {
    pub positive_words: Vec<String>,
    pub negative_words: Vec<String>,
    pub question_hints: Vec<String>,
    pub question_prefixes: Vec<String>,
    pub question_labels: Vec<QuestionLabelRule>,
}
