use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, anyhow, bail};
use linfa::{
    DatasetBase,
    traits::{Fit, Predict},
};
use linfa_clustering::KMeans;
use ndarray::{Array1, Array2, Array3, Axis, s};
use ort::{session::Session, value::TensorRef};
use tokenizers::{Encoding, Tokenizer};

use crate::{
    analysis::{
        classify_sentiment_with_config, extract_question_with_config, question_labels_with_config,
        sentiment_label_text,
    },
    models::{
        ClusterInsight, ClusterMember, ClusterOverview, KeywordCount, MessageRecord, MessageTag,
        TagConfig,
    },
    tag_config::default_tag_config,
};

#[derive(Debug, Clone)]
pub struct ClusterAnalysisConfig {
    pub tokenizer_path: String,
    pub model_path: String,
    pub cluster_count: usize,
    pub max_length: usize,
    pub sample_limit: usize,
}

impl Default for ClusterAnalysisConfig {
    fn default() -> Self {
        Self {
            tokenizer_path: "tokenizer.json".to_string(),
            model_path: "model.onnx".to_string(),
            cluster_count: 8,
            max_length: 32,
            sample_limit: 3,
        }
    }
}

struct PreparedMessage {
    message: MessageRecord,
    tokens: Vec<String>,
    tag: MessageTag,
    embedding: Array1<f32>,
}

pub fn analyze_clusters(
    messages: &[MessageRecord],
    config: &ClusterAnalysisConfig,
) -> Result<ClusterOverview> {
    let tag_config = default_tag_config();
    analyze_clusters_with_tags(messages, config, &tag_config)
}

pub fn analyze_clusters_with_tags(
    messages: &[MessageRecord],
    config: &ClusterAnalysisConfig,
    tag_config: &TagConfig,
) -> Result<ClusterOverview> {
    let texts = messages
        .iter()
        .map(|message| message.content.trim())
        .filter(|content| !content.is_empty())
        .count();
    if texts == 0 {
        return Ok(ClusterOverview {
            total_messages: messages.len(),
            embedded_messages: 0,
            embedding_dim: 0,
            cluster_count: 0,
            clusters: Vec::new(),
        });
    }

    let tokenizer = Tokenizer::from_file(&config.tokenizer_path)
        .map_err(|err| anyhow!("failed to load tokenizer {}: {err}", config.tokenizer_path))?;
    let mut session = build_session(Path::new(&config.model_path))?;
    let prepared = embed_messages(messages, &tokenizer, &mut session, config, tag_config)?;
    if prepared.is_empty() {
        bail!("no messages could be embedded")
    }

    let embedding_dim = prepared[0].embedding.len();
    let cluster_count = config
        .cluster_count
        .max(1)
        .min(prepared.len().max(1));

    let mut records = Array2::<f32>::zeros((prepared.len(), embedding_dim));
    for (row, item) in prepared.iter().enumerate() {
        records.row_mut(row).assign(&item.embedding.view());
    }

    let dataset = DatasetBase::from(records);
    let model = KMeans::params(cluster_count)
        .max_n_iterations(100)
        .fit(&dataset)
        .context("failed to fit KMeans model")?;
    let memberships = model.predict(dataset.records());
    let centroids = model.centroids();

    let mut grouped: Vec<Vec<(usize, f32)>> = vec![Vec::new(); cluster_count];
    for (index, cluster_id) in memberships.iter().enumerate() {
        let distance = l2_distance(
            &prepared[index].embedding.view(),
            &centroids.row(*cluster_id).to_owned().view(),
        );
        grouped[*cluster_id].push((index, distance));
    }

    let clusters = grouped
        .into_iter()
        .enumerate()
        .filter(|(_, items)| !items.is_empty())
        .map(|(cluster_id, mut items)| {
            items.sort_by(|a, b| a.1.total_cmp(&b.1));
            build_cluster(cluster_id, &items, &prepared, config.sample_limit)
        })
        .collect::<Vec<_>>();

    Ok(ClusterOverview {
        total_messages: messages.len(),
        embedded_messages: prepared.len(),
        embedding_dim,
        cluster_count: clusters.len(),
        clusters,
    })
}

fn embed_messages(
    messages: &[MessageRecord],
    tokenizer: &Tokenizer,
    session: &mut Session,
    config: &ClusterAnalysisConfig,
    tag_config: &TagConfig,
) -> Result<Vec<PreparedMessage>> {
    let mut rows = Vec::new();
    for chunk in messages.chunks(32) {
        let texts = chunk
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>();
        let encodings = tokenizer
            .encode_batch(texts, true)
            .map_err(|err| anyhow!("failed to tokenize text batch: {err}"))?;
        let embeddings = run_batch(session, &encodings, config.max_length)?;
        for ((message, encoding), embedding) in chunk
            .iter()
            .cloned()
            .zip(encodings.into_iter())
            .zip(embeddings.into_iter())
        {
            rows.push(PreparedMessage {
                tokens: normalize_tokens(&encoding),
                tag: build_message_tag(&message.content, tag_config),
                message,
                embedding,
            });
        }
    }
    Ok(rows)
}

fn build_session(model_path: &Path) -> Result<Session> {
    ort::init().commit()?;
    Session::builder()?
        .commit_from_file(model_path)
        .with_context(|| format!("failed to load onnx model {}", model_path.display()))
}

fn run_batch(session: &mut Session, encodings: &[Encoding], max_length: usize) -> Result<Vec<Array1<f32>>> {
    let batch = encodings.len();
    let seq_len = max_length.max(1);
    let mut input_ids = Array2::<i64>::zeros((batch, seq_len));
    let mut attention_mask = Array2::<i64>::zeros((batch, seq_len));
    let mut token_type_ids = Array2::<i64>::zeros((batch, seq_len));

    for (row, encoding) in encodings.iter().enumerate() {
        fill_row(input_ids.slice_mut(s![row, ..]), encoding.get_ids(), seq_len);
        fill_row(
            attention_mask.slice_mut(s![row, ..]),
            encoding.get_attention_mask(),
            seq_len,
        );
        fill_row(
            token_type_ids.slice_mut(s![row, ..]),
            encoding.get_type_ids(),
            seq_len,
        );
    }

    let input_names = session
        .inputs
        .iter()
        .map(|input| input.name.as_str())
        .collect::<Vec<_>>();
    let input_ids_tensor = TensorRef::from_array_view((
        [batch, seq_len],
        input_ids
            .as_slice()
            .context("input_ids array is not contiguous")?,
    ))?;
    let attention_mask_tensor = TensorRef::from_array_view((
        [batch, seq_len],
        attention_mask
            .as_slice()
            .context("attention_mask array is not contiguous")?,
    ))?;
    let token_type_ids_tensor = TensorRef::from_array_view((
        [batch, seq_len],
        token_type_ids
            .as_slice()
            .context("token_type_ids array is not contiguous")?,
    ))?;

    let outputs = if input_names.iter().any(|name| *name == "token_type_ids") {
        session.run(ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids_tensor
        ])?
    } else {
        session.run(ort::inputs![
            "input_ids" => input_ids_tensor,
            "attention_mask" => attention_mask_tensor
        ])?
    };

    let (_, value) = outputs
        .iter()
        .next()
        .context("onnx model did not return any outputs")?;
    let (shape, data) = value
        .try_extract_tensor::<f32>()
        .context("failed to read f32 embedding tensor from onnx output")?;
    let hidden = Array3::from_shape_vec(
        (
            shape[0] as usize,
            shape[1] as usize,
            shape[2] as usize,
        ),
        data.to_vec(),
    )
        .context("expected a [batch, seq, hidden] embedding tensor")?;

    Ok(mean_pool(&hidden, &attention_mask))
}

fn mean_pool(hidden: &Array3<f32>, attention_mask: &Array2<i64>) -> Vec<Array1<f32>> {
    let mut pooled = Vec::with_capacity(hidden.len_of(Axis(0)));
    for batch_index in 0..hidden.len_of(Axis(0)) {
        let token_vectors = hidden.slice(s![batch_index, .., ..]);
        let mask = attention_mask.slice(s![batch_index, ..]);
        let mut sum = Array1::<f32>::zeros(token_vectors.len_of(Axis(1)));
        let mut count = 0f32;

        for (token_index, weight) in mask.iter().enumerate() {
            if *weight == 0 {
                continue;
            }
            sum += &token_vectors.row(token_index).to_owned();
            count += 1.0;
        }

        if count > 0.0 {
            sum /= count;
        }
        pooled.push(sum);
    }
    pooled
}

fn fill_row(mut row: ndarray::ArrayViewMut1<'_, i64>, values: &[u32], seq_len: usize) {
    for (index, value) in values.iter().take(seq_len).enumerate() {
        row[index] = i64::from(*value);
    }
}

fn normalize_tokens(encoding: &Encoding) -> Vec<String> {
    encoding
        .get_tokens()
        .iter()
        .filter_map(|token| normalize_token(token))
        .collect()
}

fn normalize_token(token: &str) -> Option<String> {
    let token = token.trim().trim_start_matches("##").trim_start_matches('▁');
    if token.is_empty() {
        return None;
    }
    if token.starts_with('[') && token.ends_with(']') {
        return None;
    }
    if token.starts_with('<') && token.ends_with('>') {
        return None;
    }
    if token.chars().all(|ch| ch.is_ascii_punctuation()) {
        return None;
    }
    Some(token.to_string())
}

fn build_message_tag(content: &str, tag_config: &TagConfig) -> MessageTag {
    let sentiment =
        sentiment_label_text(classify_sentiment_with_config(content, tag_config)).to_string();
    let question_labels = question_labels_with_config(content, tag_config);
    MessageTag {
        sentiment,
        is_question: extract_question_with_config(content, tag_config).is_some(),
        question_labels,
    }
}

fn build_cluster(
    cluster_id: usize,
    items: &[(usize, f32)],
    prepared: &[PreparedMessage],
    sample_limit: usize,
) -> ClusterInsight {
    let mut keywords = HashMap::new();
    let mut question_label_counts = HashMap::new();
    let mut positive = 0usize;
    let mut neutral = 0usize;
    let mut negative = 0usize;
    let mut question_count = 0usize;

    for (index, _) in items {
        let item = &prepared[*index];
        for token in &item.tokens {
            *keywords.entry(token.clone()).or_insert(0usize) += 1;
        }
        for label in &item.tag.question_labels {
            *question_label_counts.entry(label.clone()).or_insert(0usize) += 1;
        }
        if item.tag.is_question {
            question_count += 1;
        }
        match item.tag.sentiment.as_str() {
            "positive" => positive += 1,
            "negative" => negative += 1,
            _ => neutral += 1,
        }
    }

    let samples = items
        .iter()
        .take(sample_limit.max(1))
        .map(|(index, distance)| {
            let item = &prepared[*index];
            ClusterMember {
                message_id: item.message.id,
                username: item.message.username.clone(),
                content: item.message.content.clone(),
                sent_at: item.message.sent_at,
                distance: *distance,
                tag: item.tag.clone(),
            }
        })
        .collect::<Vec<_>>();

    ClusterInsight {
        cluster_id,
        size: items.len(),
        dominant_sentiment: dominant_sentiment(positive, neutral, negative).to_string(),
        question_ratio: question_count as f64 / items.len() as f64,
        top_keywords: top_counts(keywords, 8),
        top_question_labels: top_counts(question_label_counts, 5),
        samples,
    }
}

fn dominant_sentiment(positive: usize, neutral: usize, negative: usize) -> &'static str {
    if positive >= neutral && positive >= negative {
        "positive"
    } else if negative >= positive && negative >= neutral {
        "negative"
    } else {
        "neutral"
    }
}

fn top_counts(map: HashMap<String, usize>, limit: usize) -> Vec<KeywordCount> {
    let mut items = map
        .into_iter()
        .map(|(keyword, count)| KeywordCount { keyword, count })
        .collect::<Vec<_>>();
    items.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.keyword.cmp(&b.keyword)));
    items.truncate(limit);
    items
}

fn l2_distance(a: &ndarray::ArrayView1<'_, f32>, b: &ndarray::ArrayView1<'_, f32>) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(lhs, rhs)| {
            let delta = lhs - rhs;
            delta * delta
        })
        .sum::<f32>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_normalization_filters_special_tokens() {
        assert_eq!(normalize_token("[CLS]"), None);
        assert_eq!(normalize_token("##价格"), Some("价格".to_string()));
        assert_eq!(normalize_token("▁发货"), Some("发货".to_string()));
    }

    #[test]
    fn cluster_tagging_works() {
        let config = default_tag_config();
        let tag = build_message_tag("这个价格多少，多久发货？", &config);
        assert_eq!(tag.sentiment, "neutral");
        assert!(tag.is_question);
        assert_eq!(tag.question_labels, vec!["price", "shipping", "time"]);
    }
}
