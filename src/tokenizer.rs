use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Json(serde_json::Error),
    UnknownChar(char),
    UnknownToken(usize),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Io(err) => write!(f, "io error: {err}"),
            TokenizerError::Json(err) => write!(f, "json error: {err}"),
            TokenizerError::UnknownChar(ch) => {
                write!(f, "character {ch:?} is not in the vocabulary")
            }
            TokenizerError::UnknownToken(id) => {
                write!(f, "token id {id} is out of vocabulary range")
            }
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(err: std::io::Error) -> Self {
        TokenizerError::Io(err)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(err: serde_json::Error) -> Self {
        TokenizerError::Json(err)
    }
}

/// A minimal character-level tokenizer.
///
/// Every unique character of the training corpus becomes one token. The
/// vocabulary is sorted by character so that building it from the same text is
/// deterministic across runs and platforms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharTokenizer {
    vocab: Vec<char>,
}

impl CharTokenizer {
    /// Build a tokenizer from raw training text.
    pub fn from_text(text: &str) -> Self {
        let vocab: Vec<char> = text.chars().collect::<BTreeSet<_>>().into_iter().collect();
        Self { vocab }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn vocab(&self) -> &[char] {
        &self.vocab
    }

    /// Encode text into token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, TokenizerError> {
        let lookup: HashMap<char, usize> = self
            .vocab
            .iter()
            .enumerate()
            .map(|(id, &ch)| (ch, id))
            .collect();

        text.chars()
            .map(|ch| {
                lookup
                    .get(&ch)
                    .copied()
                    .ok_or(TokenizerError::UnknownChar(ch))
            })
            .collect()
    }

    /// Decode token ids back into text.
    pub fn decode(&self, tokens: &[usize]) -> Result<String, TokenizerError> {
        tokens
            .iter()
            .map(|&id| {
                self.vocab
                    .get(id)
                    .copied()
                    .ok_or(TokenizerError::UnknownToken(id))
            })
            .collect()
    }

    /// Persist the vocabulary as JSON.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), TokenizerError> {
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load a vocabulary saved by [`CharTokenizer::save`].
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let content = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&content)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_is_sorted_and_deduplicated() {
        let tokenizer = CharTokenizer::from_text("hello");
        assert_eq!(tokenizer.vocab(), &['e', 'h', 'l', 'o']);
        assert_eq!(tokenizer.vocab_size(), 4);
    }

    #[test]
    fn encode_decode_roundtrip() {
        let text = "hello world!\n";
        let tokenizer = CharTokenizer::from_text(text);
        let tokens = tokenizer.encode(text).unwrap();
        assert_eq!(tokens.len(), text.chars().count());
        assert_eq!(tokenizer.decode(&tokens).unwrap(), text);
    }

    #[test]
    fn reports_unknown_characters() {
        let tokenizer = CharTokenizer::from_text("hello");
        match tokenizer.encode("héllo") {
            Err(TokenizerError::UnknownChar('é')) => {}
            other => panic!("expected UnknownChar('é'), got {other:?}"),
        }
    }

    #[test]
    fn reports_unknown_token_ids() {
        let tokenizer = CharTokenizer::from_text("ab");
        match tokenizer.decode(&[0, 5]) {
            Err(TokenizerError::UnknownToken(5)) => {}
            other => panic!("expected UnknownToken(5), got {other:?}"),
        }
    }

    #[test]
    fn save_and_load_roundtrip() {
        let tokenizer = CharTokenizer::from_text("abc");
        let path = std::env::temp_dir().join(format!(
            "simple_gpt_tokenizer_test_{}.json",
            std::process::id()
        ));
        tokenizer.save(&path).unwrap();
        let loaded = CharTokenizer::load(&path).unwrap();
        fs::remove_file(&path).ok();
        assert_eq!(loaded, tokenizer);
    }
}
