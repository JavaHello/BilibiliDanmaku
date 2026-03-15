use std::collections::{BTreeMap, HashMap, HashSet};

use crate::models::{
    AnalysisOverview, KeywordCount, MessageRecord, QuestionInsight, SentimentBreakdown,
    TimelineBucket,
};

const POSITIVE_WORDS: &[&str] = &[
    "好", "喜欢", "支持", "开心", "棒", "赞", "牛", "期待", "舒服", "可以", "爱了", "满意", "值得",
    "香", "真香", "稳", "优秀", "靠谱", "便宜", "划算",
];
const NEGATIVE_WORDS: &[&str] = &[
    "差",
    "垃圾",
    "失望",
    "生气",
    "烦",
    "恶心",
    "骗人",
    "坑",
    "贵",
    "卡顿",
    "很慢",
    "不好",
    "不行",
    "烂",
    "退钱",
    "假",
    "离谱",
    "难受",
    "糟糕",
    "别买",
    "智商税",
];
const QUESTION_HINTS: &[&str] = &[
    "吗",
    "么",
    "呢",
    "啥",
    "什么",
    "怎么",
    "为何",
    "为什么",
    "多少",
    "哪",
    "有没有",
    "是否",
    "能不能",
    "是不是",
    "几号",
    "几天",
    "多久",
    "咋样",
    "如何",
];
const PRICE_HINTS: &[&str] = &["价格", "多少钱", "多钱", "优惠", "折扣", "券", "活动", "贵不贵"];
const SHIPPING_HINTS: &[&str] = &["发货", "快递", "物流", "到货", "包邮", "几天到", "多久到"];
const PRODUCT_HINTS: &[&str] = &["尺寸", "尺码", "口味", "成分", "材质", "型号", "版本", "功效"];
const TIME_HINTS: &[&str] = &["几点", "几号", "多久", "什么时候", "多长时间", "啥时候"];
const USAGE_HINTS: &[&str] = &["怎么用", "怎么吃", "咋用", "咋吃", "适合", "能不能", "可以吗"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SentimentLabel {
    Positive,
    Neutral,
    Negative,
}

pub fn build_overview(
    messages: &[MessageRecord],
    question_limit: usize,
    bucket_secs: i64,
) -> AnalysisOverview {
    AnalysisOverview {
        total_messages: messages.len(),
        top_questions: top_questions(messages, question_limit),
        sentiment: sentiment_breakdown(messages),
        timeline: timeline(messages, bucket_secs),
    }
}

pub fn top_questions(messages: &[MessageRecord], limit: usize) -> Vec<QuestionInsight> {
    let mut grouped: HashMap<String, (usize, HashSet<String>, i64)> = HashMap::new();

    for message in messages {
        let Some(normalized) = extract_question(&message.content) else {
            continue;
        };
        let entry = grouped
            .entry(normalized)
            .or_insert_with(|| (0, HashSet::new(), message.sent_at));
        entry.0 += 1;
        entry.1.insert(message.username.clone());
        entry.2 = entry.2.max(message.sent_at);
    }

    let mut items = grouped
        .into_iter()
        .map(|(question, (count, users, latest_ts))| {
            let mut sample_users = users.into_iter().collect::<Vec<_>>();
            sample_users.sort();
            sample_users.truncate(3);
            QuestionInsight {
                question,
                count,
                sample_users,
                latest_ts,
            }
        })
        .collect::<Vec<_>>();

    items.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| b.latest_ts.cmp(&a.latest_ts))
            .then_with(|| a.question.cmp(&b.question))
    });
    items.truncate(limit);
    items
}

pub fn sentiment_breakdown(messages: &[MessageRecord]) -> SentimentBreakdown {
    let mut positive = 0usize;
    let mut neutral = 0usize;
    let mut negative = 0usize;
    let mut positive_words: HashMap<String, usize> = HashMap::new();
    let mut negative_words: HashMap<String, usize> = HashMap::new();

    for message in messages {
        let label = classify_sentiment(&message.content);
        match label {
            SentimentLabel::Positive => positive += 1,
            SentimentLabel::Neutral => neutral += 1,
            SentimentLabel::Negative => negative += 1,
        }

        for word in POSITIVE_WORDS
            .iter()
            .filter(|word| message.content.contains(**word))
        {
            *positive_words.entry((*word).to_string()).or_default() += 1;
        }
        for word in NEGATIVE_WORDS
            .iter()
            .filter(|word| message.content.contains(**word))
        {
            *negative_words.entry((*word).to_string()).or_default() += 1;
        }
    }

    let total = messages.len().max(1) as f64;
    SentimentBreakdown {
        positive,
        neutral,
        negative,
        positive_ratio: positive as f64 / total,
        negative_ratio: negative as f64 / total,
        dominant: dominant_label(positive, neutral, negative).to_string(),
        top_positive_keywords: keyword_counts(positive_words, 8),
        top_negative_keywords: keyword_counts(negative_words, 8),
    }
}

pub fn timeline(messages: &[MessageRecord], bucket_secs: i64) -> Vec<TimelineBucket> {
    let bucket_ms = bucket_secs.max(60) * 1000;
    let mut buckets: BTreeMap<i64, TimelineBucket> = BTreeMap::new();

    for message in messages {
        let ts = normalize_ts_ms(message.sent_at);
        let bucket_start = ts / bucket_ms * bucket_ms;
        let entry = buckets.entry(bucket_start).or_insert(TimelineBucket {
            bucket_start,
            bucket_end: bucket_start + bucket_ms,
            total_messages: 0,
            positive_messages: 0,
            neutral_messages: 0,
            negative_messages: 0,
            question_messages: 0,
        });

        entry.total_messages += 1;
        if extract_question(&message.content).is_some() {
            entry.question_messages += 1;
        }
        match classify_sentiment(&message.content) {
            SentimentLabel::Positive => entry.positive_messages += 1,
            SentimentLabel::Neutral => entry.neutral_messages += 1,
            SentimentLabel::Negative => entry.negative_messages += 1,
        }
    }

    buckets.into_values().collect()
}

pub fn extract_question(content: &str) -> Option<String> {
    let trimmed = content.trim();
    if trimmed.chars().count() < 3 || trimmed.chars().count() > 80 {
        return None;
    }
    let is_question = trimmed.contains('?')
        || trimmed.contains('？')
        || QUESTION_HINTS.iter().any(|hint| trimmed.contains(hint));
    if !is_question {
        return None;
    }

    let mut normalized = trimmed
        .replace('？', "?")
        .replace('！', "")
        .replace('。', "")
        .replace('，', " ")
        .replace(',', " ")
        .replace('/', " ")
        .replace('\\', " ")
        .replace('\n', " ");
    for prefix in ["主播", "请问", "我想问", "想问下", "想问问"] {
        normalized = normalized.trim_start_matches(prefix).trim().to_string();
    }

    let normalized = normalized
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches('?')
        .trim()
        .to_string();

    if normalized.chars().count() < 3 {
        return None;
    }
    Some(normalized)
}

pub fn classify_sentiment(content: &str) -> SentimentLabel {
    let positive_hits = POSITIVE_WORDS
        .iter()
        .filter(|word| content.contains(**word))
        .count();
    let negative_hits = NEGATIVE_WORDS
        .iter()
        .filter(|word| content.contains(**word))
        .count();

    if negative_hits > positive_hits {
        SentimentLabel::Negative
    } else if positive_hits > negative_hits {
        SentimentLabel::Positive
    } else {
        SentimentLabel::Neutral
    }
}

pub fn sentiment_label_text(label: SentimentLabel) -> &'static str {
    match label {
        SentimentLabel::Positive => "positive",
        SentimentLabel::Neutral => "neutral",
        SentimentLabel::Negative => "negative",
    }
}

pub fn question_labels(content: &str) -> Vec<String> {
    if extract_question(content).is_none() {
        return Vec::new();
    }

    let mut labels = Vec::new();
    push_label_if_any(&mut labels, content, PRICE_HINTS, "price");
    push_label_if_any(&mut labels, content, SHIPPING_HINTS, "shipping");
    push_label_if_any(&mut labels, content, PRODUCT_HINTS, "product");
    push_label_if_any(&mut labels, content, TIME_HINTS, "time");
    push_label_if_any(&mut labels, content, USAGE_HINTS, "usage");
    if labels.is_empty() {
        labels.push("general".to_string());
    }
    labels
}

pub fn normalize_ts_ms(ts: i64) -> i64 {
    if ts < 1_000_000_000_000 {
        ts * 1000
    } else {
        ts
    }
}

fn dominant_label(positive: usize, neutral: usize, negative: usize) -> &'static str {
    if positive >= neutral && positive >= negative {
        "positive"
    } else if negative >= positive && negative >= neutral {
        "negative"
    } else {
        "neutral"
    }
}

fn keyword_counts(map: HashMap<String, usize>, limit: usize) -> Vec<KeywordCount> {
    let mut items = map
        .into_iter()
        .map(|(keyword, count)| KeywordCount { keyword, count })
        .collect::<Vec<_>>();
    items.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.keyword.cmp(&b.keyword))
    });
    items.truncate(limit);
    items
}

fn push_label_if_any(labels: &mut Vec<String>, content: &str, hints: &[&str], label: &str) {
    if hints.iter().any(|hint| content.contains(hint)) {
        labels.push(label.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::MessageRecord;

    fn msg(content: &str) -> MessageRecord {
        MessageRecord {
            id: 1,
            room_id: 1,
            real_room_id: 1,
            uid: None,
            username: "alice".into(),
            medal_name: None,
            medal_level: None,
            content: content.into(),
            message_type: "danmaku".into(),
            sent_at: 1_773_546_787_199,
            raw_json: "{}".into(),
        }
    }

    #[test]
    fn question_extraction_works() {
        assert_eq!(
            extract_question("主播请问这个能买吗？"),
            Some("这个能买吗".into())
        );
    }

    #[test]
    fn sentiment_classification_works() {
        assert_eq!(
            classify_sentiment("这个价格真香，挺喜欢"),
            SentimentLabel::Positive
        );
        assert_eq!(
            classify_sentiment("太贵了，像骗人"),
            SentimentLabel::Negative
        );
        assert_eq!(classify_sentiment("路过打卡"), SentimentLabel::Neutral);
    }

    #[test]
    fn question_labels_works() {
        assert_eq!(
            question_labels("这个价格多少，多久发货？"),
            vec![
                "price".to_string(),
                "shipping".to_string(),
                "time".to_string()
            ]
        );
        assert_eq!(question_labels("路过打卡"), Vec::<String>::new());
    }

    #[test]
    fn timeline_groups_messages() {
        let points = timeline(&[msg("这个能买吗？"), msg("真香")], 300);
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].total_messages, 2);
    }
}
