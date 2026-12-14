use crate::error::DurerError;

/// Normalize a GSM8K numeric string (`18.50` -> `18.5`, `$1,234.0` -> `1234`, `-3.00` -> `-3`).
pub fn normalize_number(raw: &str) -> Option<String> {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        if matches!(ch, ',' | '$' | ' ') {
            continue;
        }
        cleaned.push(ch);
    }
    if cleaned.is_empty() {
        return None;
    }

    let (neg, body) = if let Some(rest) = cleaned.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = cleaned.strip_prefix('+') {
        (false, rest)
    } else {
        (false, cleaned.as_str())
    };
    if body.is_empty() {
        return None;
    }

    let mut dot_count = 0usize;
    let mut digit_count = 0usize;
    for b in body.bytes() {
        if b == b'.' {
            dot_count += 1;
            if dot_count > 1 {
                return None;
            }
        } else if b.is_ascii_digit() {
            digit_count += 1;
        } else {
            return None;
        }
    }
    if digit_count == 0 {
        return None;
    }

    let (int_raw, frac_raw) = body.split_once('.').unwrap_or((body, ""));
    let int_trimmed = int_raw.trim_start_matches('0');
    let int_part = if int_trimmed.is_empty() {
        "0"
    } else {
        int_trimmed
    };
    let frac_trimmed = frac_raw.trim_end_matches('0');

    if int_part == "0" && frac_trimmed.is_empty() {
        return Some("0".to_string());
    }

    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push_str(int_part);
    if !frac_trimmed.is_empty() {
        out.push('.');
        out.push_str(frac_trimmed);
    }
    Some(out)
}

/// Scan numeric spans matching `-?\$?\d[\d,]*(?:\.\d+)?` without backtracking regex engines.
fn find_number_tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < n {
        let start = i;
        let mut cursor = i;
        if bytes[cursor] == b'-' {
            cursor += 1;
        }
        if cursor < n && bytes[cursor] == b'$' {
            cursor += 1;
        }
        if cursor >= n || !bytes[cursor].is_ascii_digit() {
            i += 1;
            continue;
        }
        cursor += 1;
        while cursor < n && (bytes[cursor].is_ascii_digit() || bytes[cursor] == b',') {
            cursor += 1;
        }
        if cursor + 1 < n && bytes[cursor] == b'.' && bytes[cursor + 1].is_ascii_digit() {
            cursor += 1;
            while cursor < n && bytes[cursor].is_ascii_digit() {
                cursor += 1;
            }
        }
        out.push(&text[start..cursor]);
        i = cursor;
    }
    out
}

/// Extract and normalize the ground-truth numeric answer after `####`.
pub fn extract_reference_answer(answer_text: &str) -> Result<String, DurerError> {
    let (_, tail) = answer_text.rsplit_once("####").ok_or_else(|| {
        DurerError::InvalidInput("Reference answer missing '####' marker".to_string())
    })?;
    let tokens = find_number_tokens(tail);
    let first = tokens.first().ok_or_else(|| {
        DurerError::InvalidInput(format!("No numeric answer found after '####' in {tail:?}"))
    })?;
    normalize_number(first)
        .ok_or_else(|| DurerError::InvalidInput(format!("Unparsable reference answer {first:?}")))
}

/// Extract normalized final number from a completion, stripping `</think>` reasoning tags if present.
pub fn extract_completion_answer(text: &str) -> Option<String> {
    let body = if let Some(idx) = text.rfind("</think>") {
        &text[idx + "</think>".len()..]
    } else {
        text
    };
    if let Some((_, tail)) = body.rsplit_once("####") {
        let tokens = find_number_tokens(tail);
        return tokens.first().and_then(|tok| normalize_number(tok));
    }
    let tokens = find_number_tokens(body);
    tokens.last().and_then(|tok| normalize_number(tok))
}

/// Return true if a completion's extracted answer matches the GSM8K reference answer.
pub fn is_gsm8k_correct(completion: &str, reference_answer_text: &str) -> Result<bool, DurerError> {
    let gold = extract_reference_answer(reference_answer_text)?;
    Ok(extract_completion_answer(completion).is_some_and(|pred| pred == gold))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsm8k_normalization_and_extraction() {
        assert_eq!(normalize_number("1,234").as_deref(), Some("1234"));
        assert_eq!(normalize_number("$18.50").as_deref(), Some("18.5"));
        assert_eq!(normalize_number("72.0").as_deref(), Some("72"));
        assert_eq!(normalize_number("-3.00").as_deref(), Some("-3"));
        assert_eq!(normalize_number("-0.00").as_deref(), Some("0"));
        assert_eq!(normalize_number("007.500").as_deref(), Some("7.5"));
        assert_eq!(normalize_number("not-a-number"), None);

        assert_eq!(
            extract_completion_answer("100 </think> step 1\n#### $72.0").as_deref(),
            Some("72")
        );
        assert_eq!(
            extract_completion_answer("total is 36 dollars").as_deref(),
            Some("36")
        );
        assert_eq!(
            extract_completion_answer("123 </think> No answer given."),
            None
        );
        assert!(is_gsm8k_correct("#### 42.0", "work\n#### 42").unwrap());
        assert!(!is_gsm8k_correct("#### 41", "work\n#### 42").unwrap());
    }
}
