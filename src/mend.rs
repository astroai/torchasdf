//! YAML that PyYAML reads, although its rules forbid it.
//!
//! The lines of a list in brackets, and those of a text in quotes, should be further to the right than what the list or
//! the text belongs to. PyYAML does not care, and among the reference files of Webb is one that somebody has changed by
//! hand without that. Spaces in front of such lines mean nothing, so here they get some.

/// How far it is to the first character that is no space, comment, tag or anchor, or one of the `marks`.
fn skip(text: &[char], mut at: usize, marks: &[char]) -> usize {
    while let Some(c) = text.get(at) {
        let is_first = at == 0 || text[at - 1].is_whitespace();
        at += match c {
            '#' if is_first => text[at..].iter().take_while(|c| **c != '\n').count(),
            '!' | '&' => text[at..].iter().take_while(|c| !c.is_whitespace()).count(),
            c if c.is_whitespace() || marks.contains(c) => 1,
            _ => break,
        };
    }
    at
}

/// Where the lines begin within the brackets or quotes that open at `at`, and where these end. None if they never do.
fn lines_within(text: &[char], mut at: usize) -> Option<(Vec<usize>, usize)> {
    let mut lines = vec![];
    let mut depth = 0;
    // A quote within a word is a letter of it.
    let mut is_word = false;
    loop {
        if !is_word {
            let next = skip(text, at, &[]);
            lines.extend((at..next).filter(|i| text[*i] == '\n').map(|i| i + 1));
            at = next;
        }
        let c = *text.get(at)?;
        at += 1;
        match c {
            '\n' => lines.push(at),
            '#' if text[at - 2].is_whitespace() => {
                at += text[at..].iter().take_while(|c| **c != '\n').count();
            }
            '[' | '{' => (depth, is_word) = (depth + 1, false),
            ']' | '}' => (depth, is_word) = (depth - 1, true),
            ',' => is_word = false,
            // Behind a key.
            ':' if text.get(at).is_none_or(|c| c.is_whitespace() || "[]{},".contains(*c)) => is_word = false,
            '\'' | '"' if !is_word => {
                loop {
                    let inside = *text.get(at)?;
                    at += 1;
                    match inside {
                        '\n' => lines.push(at),
                        // One quote stands for itself behind another one, or behind a backslash.
                        '\'' if c == '\'' && text.get(at) == Some(&c) => at += 1,
                        '\\' if c == '"' && text.get(at) != Some(&'\n') => at += 1,
                        _ if inside == c => break,
                        _ => {}
                    }
                }
                is_word = true;
            }
            _ => is_word = true,
        }
        if depth == 0 {
            return Some((lines, at));
        }
    }
}

/// A text with more spaces in it, and the place from where on it is another one. None if this cannot help.
///
/// The parser has stopped at `error`. Before that, it has read up to `last`, and the lists and maps that begin at the
/// places in `open` were not at their end. All of these are counted in characters.
pub fn mend(text: &str, open: &[usize], last: usize, error: usize) -> Option<(String, usize)> {
    let text: Vec<char> = text.chars().collect();
    let is_one_of = |at: &usize, wanted: &str| text.get(*at).is_some_and(|c| wanted.contains(*c));
    // For the parser, a list with dashes can begin at its first item, so brackets there can be closed already.
    let known = open.iter().map(|at| skip(&text, *at, &[])).filter(|at| is_one_of(at, "[{"));
    let known = known.filter_map(|start| Some((start, lines_within(&text, start)?))).find(|(_, (_, end))| *end > last);
    let (start, (lines, _)) = known.or_else(|| {
        let start = skip(&text, last, &[':', '-', '?']);
        let is_it = start <= error && is_one_of(&start, "[{'\"");
        if is_it { Some((start, lines_within(&text, start)?)) } else { None }
    })?;
    // One more than there are in front of the first line is always enough.
    let spaces = text[..start].iter().rev().take_while(|c| **c != '\n').count() + 1;
    if lines.is_empty() || lines.len().checked_mul(spaces)? > text.len() + (1 << 20) {
        return None;
    }
    let mut made = String::with_capacity(text.len() + lines.len() * spaces);
    let mut from = 0;
    for line in lines {
        made.extend(&text[from..line]);
        made.extend(std::iter::repeat_n(' ', spaces));
        from = line;
    }
    made.extend(&text[from..]);
    Some((made, start))
}
