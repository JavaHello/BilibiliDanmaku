use std::{fs, path::Path};

use anyhow::{Context, Result};

use crate::models::{QuestionLabelRule, TagConfig};

pub fn default_tag_config() -> TagConfig {
    TagConfig {
        positive_words: vec![
            "好", "喜欢", "支持", "开心", "棒", "赞", "牛", "期待", "舒服", "可以", "爱了",
            "满意", "值得", "香", "真香", "稳", "优秀", "靠谱", "便宜", "划算",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        negative_words: vec![
            "差", "垃圾", "失望", "生气", "烦", "恶心", "骗人", "坑", "贵", "卡顿", "很慢",
            "不好", "不行", "烂", "退钱", "假", "离谱", "难受", "糟糕", "别买", "智商税",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        question_hints: vec![
            "吗", "么", "呢", "啥", "什么", "怎么", "为何", "为什么", "多少", "哪", "有没有",
            "是否", "能不能", "是不是", "几号", "几天", "多久", "咋样", "如何",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        question_prefixes: vec!["主播", "请问", "我想问", "想问下", "想问问"]
            .into_iter()
            .map(str::to_string)
            .collect(),
        question_labels: vec![
            QuestionLabelRule {
                label: "price".to_string(),
                hints: vec!["价格", "多少钱", "多钱", "优惠", "折扣", "券", "活动", "贵不贵"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            },
            QuestionLabelRule {
                label: "shipping".to_string(),
                hints: vec!["发货", "快递", "物流", "到货", "包邮", "几天到", "多久到"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            },
            QuestionLabelRule {
                label: "product".to_string(),
                hints: vec!["尺寸", "尺码", "口味", "成分", "材质", "型号", "版本", "功效"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            },
            QuestionLabelRule {
                label: "time".to_string(),
                hints: vec!["几点", "几号", "多久", "什么时候", "多长时间", "啥时候"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            },
            QuestionLabelRule {
                label: "usage".to_string(),
                hints: vec!["怎么用", "怎么吃", "咋用", "咋吃", "适合", "能不能", "可以吗"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
            },
        ],
    }
}

pub fn ensure_tag_config(path: &Path) -> Result<()> {
    if path.exists() {
        return Ok(());
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create tag config dir {}", parent.display()))?;
    }
    write_tag_config(path, &default_tag_config())
}

pub fn read_tag_config(path: &Path) -> Result<TagConfig> {
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read tag config {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse tag config {}", path.display()))
}

pub fn write_tag_config(path: &Path, config: &TagConfig) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(config)?;
    fs::write(path, bytes)
        .with_context(|| format!("failed to write tag config {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_has_expected_labels() {
        let config = default_tag_config();
        assert!(config.question_labels.iter().any(|item| item.label == "price"));
        assert!(config.positive_words.iter().any(|item| item == "真香"));
    }
}
