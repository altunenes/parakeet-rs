//! Hotword boosting, ported from NeMo's boosting tree (TurboBias 2.0, arXiv 2608.21343).
//!
//! Phrases are stored in a trie of tokens. While decoding, a token that continues a phrase
//! gets a bonus. If the phrase stops halfway, the bonus given so far is taken back.
//!
//! [`Hotwords::case_insensitive`] builds the trie over lowercase characters and adds an arc
//! for every token that spells the same text ("▁J", "▁j", "▁Jav", ...). So it doesn't matter
//! how a word is cased or split into tokens.

use crate::nemotron::SentencePieceVocab;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Bonus for the first token of a phrase.
const CONTEXT_SCORE: f64 = 1.0;
/// The tokens after the first get `CONTEXT_SCORE * DEPTH_SCALING + ln(depth + 1)`.
const DEPTH_SCALING: f64 = 2.0;
/// How a token's bonus is split over its characters. With 10, almost all of it goes to the
/// last character.
const SPREAD_TEMPERATURE: i32 = 10;
const ROOT: usize = 0;

#[derive(Debug, Clone, Default)]
struct Node {
    token_score: f64,
    node_score: f64,
    is_end: bool,
    /// All arcs, including the other spellings.
    next: BTreeMap<usize, usize>,
    /// Only the arcs of the plain trie. The fail links are built from these.
    primary: BTreeMap<usize, usize>,
    fail: usize,
}

fn token_score(depth: usize) -> f64 {
    if depth > 0 {
        CONTEXT_SCORE * DEPTH_SCALING + ((depth + 1) as f64).ln()
    } else {
        CONTEXT_SCORE
    }
}

/// The phrase graph used while decoding. State 0 is the start. Each hypothesis keeps its
/// own state.
#[derive(Debug, Clone)]
pub struct Hotwords {
    /// For each state: token -> (next state, bonus).
    arcs: Vec<BTreeMap<usize, (usize, f32)>>,
    /// For each state: where to go when no arc matches, and the bonus for going there. The
    /// bonus is negative when it takes back an unfinished phrase.
    backoff: Vec<(usize, f32)>,
}

impl Hotwords {
    /// Builds the graph from the token ids of each phrase. Empty phrases are skipped, and if
    /// none is left this returns `None`.
    pub fn new(phrases: &[Vec<usize>]) -> Option<Self> {
        let mut nodes = vec![Node::default()];
        for tokens in phrases.iter().filter(|t| !t.is_empty()) {
            let mut node = ROOT;
            for (depth, &token) in tokens.iter().enumerate() {
                let last = depth == tokens.len() - 1;
                node = match nodes[node].next.get(&token) {
                    // The node is already there. Like NeMo, keep the larger of its token score
                    // and the first token's score, and leave the nodes below as they are.
                    Some(&child) => {
                        let score = CONTEXT_SCORE.max(nodes[child].token_score);
                        nodes[child].token_score = score;
                        nodes[child].node_score = nodes[node].node_score + score;
                        nodes[child].is_end |= last;
                        child
                    }
                    None => {
                        let score = token_score(depth);
                        nodes.push(Node {
                            token_score: score,
                            node_score: nodes[node].node_score + score,
                            is_end: last,
                            ..Node::default()
                        });
                        let child = nodes.len() - 1;
                        nodes[node].next.insert(token, child);
                        nodes[node].primary.insert(token, child);
                        child
                    }
                };
            }
        }
        Self::finish(nodes)
    }

    /// Builds the graph from phrases as the user typed them, for a model whose tokenizer is
    /// `vocab`. Casing doesn't matter. Returns `None` if no phrase has any tokens.
    pub(crate) fn from_phrases(phrases: &[&str], vocab: &SentencePieceVocab) -> Option<Self> {
        let pieces: Vec<&str> = (0..vocab.size()).filter_map(|id| vocab.piece(id)).collect();
        let known: HashSet<char> = pieces
            .iter()
            .filter(|p| !(p.starts_with('<') && p.ends_with('>')))
            .flat_map(|p| p.chars())
            .collect();
        let mut ids: Vec<Vec<usize>> = Vec::new();
        for phrase in phrases {
            // Lowercase first, then NFKC like the tokenizer does. Same order as NeMo.
            let mut text = tokenizers::NormalizedString::from(phrase.trim().to_lowercase());
            // A character the model can't write would become <unk>, and boosting would then
            // push the model to write <unk>. Such characters count as spaces, so "TF-IDF"
            // becomes "tf idf" for a model without "-".
            let text: String = text
                .nfkc()
                .get()
                .chars()
                .map(|c| if known.contains(&c) { c } else { ' ' })
                .collect();
            let tokens = vocab.encode(&text);
            if !ids.contains(&tokens) {
                ids.push(tokens);
            }
        }
        Self::case_insensitive(&ids, &Spelling::new(&pieces))
    }

    /// Same as [`Hotwords::new`], but casing doesn't matter. `phrases` are the token ids of
    /// each phrase written in lowercase.
    pub fn case_insensitive(phrases: &[Vec<usize>], spelling: &Spelling) -> Option<Self> {
        let mut nodes = vec![Node::default()];
        for tokens in phrases.iter().filter(|t| !t.is_empty()) {
            let (lengths, groups) = spelling.representations(tokens);
            let n = groups.len();
            if n == 0 {
                continue;
            }
            // Split each token's score over its characters. The node after the last
            // character of a token is on the main path.
            let mut char_scores = vec![0.0f64; n];
            let mut on_primary = vec![false; n];
            let mut primary_scores = vec![0.0f64; n];
            let mut back = vec![0usize; n];
            let mut k = 0;
            for (depth, &len) in lengths.iter().enumerate() {
                on_primary[k + len - 1] = true;
                let score = token_score(depth);
                for (t, p) in spread(len).into_iter().enumerate() {
                    char_scores[k + t] = score * p;
                }
                primary_scores[k + len - 1] = score;
                back[k + len - 1] = len;
                k += len;
            }

            let mut path = vec![ROOT];
            let mut node = ROOT;
            let mut acc = 0.0f64;
            for (i, group) in groups.iter().enumerate() {
                let token = group[0].0;
                acc += char_scores[i];
                let next = match nodes[node].next.get(&token) {
                    Some(&next) => {
                        nodes[next].is_end |= i == n - 1;
                        nodes[node].primary.insert(token, next);
                        next
                    }
                    None => {
                        // A node in the middle of a token only gets what's new on top of
                        // its parent. The token's last character gets the full score below.
                        let node_score = if on_primary[i] {
                            acc
                        } else {
                            (acc - nodes[node].node_score).max(0.0)
                        };
                        nodes.push(Node {
                            node_score,
                            is_end: i == n - 1,
                            ..Node::default()
                        });
                        let next = nodes.len() - 1;
                        nodes[node].next.insert(token, next);
                        nodes[node].primary.insert(token, next);
                        for &(alt, len) in &group[1..] {
                            let from = if len == 1 {
                                node
                            } else {
                                path[path.len() - len]
                            };
                            nodes[from].next.insert(alt, next);
                        }
                        next
                    }
                };
                if on_primary[i] {
                    let score = nodes[path[path.len() - back[i]]].node_score + primary_scores[i];
                    if score > nodes[next].node_score {
                        nodes[next].node_score = score;
                    }
                }
                path.push(next);
                node = next;
            }
        }
        Self::finish(nodes)
    }

    /// Adds the fail links, then turns the trie into the arcs and backoffs used while
    /// decoding.
    fn finish(mut nodes: Vec<Node>) -> Option<Self> {
        if nodes.len() == 1 {
            return None;
        }
        let mut queue: VecDeque<usize> = nodes[ROOT].primary.values().copied().collect();
        while let Some(current) = queue.pop_front() {
            let children: Vec<(usize, usize)> = nodes[current]
                .primary
                .iter()
                .map(|(&t, &c)| (t, c))
                .collect();
            for (token, child) in children {
                let mut fail = nodes[current].fail;
                loop {
                    if let Some(&next) = nodes[fail].primary.get(&token) {
                        fail = next;
                        break;
                    }
                    if fail == ROOT {
                        break;
                    }
                    fail = nodes[fail].fail;
                }
                nodes[child].fail = fail;
                queue.push_back(child);
            }
        }

        let arcs = nodes
            .iter()
            .map(|n| {
                n.next
                    .iter()
                    .map(|(&t, &c)| (t, (c, (nodes[c].node_score - n.node_score) as f32)))
                    .collect()
            })
            .collect();
        let backoff = nodes
            .iter()
            .map(|n| {
                // No penalty for leaving a finished phrase.
                let weight = if n.is_end {
                    0.0
                } else {
                    nodes[n.fail].node_score - n.node_score
                };
                (n.fail, weight as f32)
            })
            .collect();
        Some(Self { arcs, backoff })
    }

    pub fn num_states(&self) -> usize {
        self.arcs.len()
    }

    /// The bonus for writing `token` in `state`, and the state after it.
    pub fn step(&self, mut state: usize, token: usize) -> (f32, usize) {
        let mut carried = 0.0f32;
        loop {
            if let Some(&(next, bonus)) = self.arcs[state].get(&token) {
                return (carried + bonus, next);
            }
            if state == ROOT {
                return (carried, ROOT);
            }
            let (to, weight) = self.backoff[state];
            carried += weight;
            state = to;
        }
    }

    /// Adds the bonus times `alpha` to `logits` and returns the best token and the state
    /// after it. `logits` has one value per non-blank token.
    pub fn pick(&self, state: usize, alpha: f32, logits: &[f32]) -> (usize, usize) {
        let mut boosted = logits.to_vec();
        self.add_bonus(state, alpha, &mut boosted);
        // On a tie take the first one, as torch does.
        let mut token = 0;
        for (i, &value) in boosted.iter().enumerate() {
            if value > boosted[token] {
                token = i;
            }
        }
        (token, self.step(state, token).1)
    }

    /// Adds the bonus of every token in `state`, times `alpha`, to `logits`.
    pub fn add_bonus(&self, mut state: usize, alpha: f32, logits: &mut [f32]) {
        let mut bonus = vec![None::<f32>; logits.len()];
        let mut carried = 0.0f32;
        loop {
            for (&token, &(_, b)) in &self.arcs[state] {
                if let Some(slot) = bonus.get_mut(token) {
                    slot.get_or_insert(carried + b);
                }
            }
            if state == ROOT {
                break;
            }
            let (to, weight) = self.backoff[state];
            carried += weight;
            state = to;
        }
        for (logit, b) in logits.iter_mut().zip(bonus) {
            *logit += b.unwrap_or(carried) * alpha;
        }
    }
}

/// Softmax of `(p + 1)^SPREAD_TEMPERATURE` over the characters of a token with `len`
/// characters.
fn spread(len: usize) -> Vec<f64> {
    let x: Vec<f64> = (0..len)
        .map(|p| ((p + 1) as f64).powi(SPREAD_TEMPERATURE))
        .collect();
    let max = x.iter().copied().fold(f64::MIN, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// How every token is spelled in lowercase characters. Used by
/// [`Hotwords::case_insensitive`].
#[derive(Debug, Clone)]
pub struct Spelling {
    /// Token id -> its lowercase character ids.
    split: Vec<Vec<usize>>,
    /// Lowercase character id -> all token ids for that character, in any case.
    alternatives: HashMap<usize, Vec<usize>>,
    /// Lowercase character ids -> all token ids spelled that way.
    by_split: HashMap<Vec<usize>, Vec<usize>>,
    /// Most characters in one token.
    longest: usize,
}

impl Spelling {
    /// `pieces` are the tokenizer pieces, by id.
    pub fn new<S: AsRef<str>>(pieces: &[S]) -> Self {
        let ids: HashMap<&str, usize> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| (p.as_ref(), i))
            .collect();
        let lower_id: Vec<usize> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let lower = p.as_ref().to_lowercase();
                match ids.get(lower.as_str()) {
                    Some(&l) if lower != p.as_ref() => l,
                    _ => i,
                }
            })
            .collect();
        let mut alternatives: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, &l) in lower_id.iter().enumerate() {
            alternatives.entry(l).or_default().push(i);
        }
        let split: Vec<Vec<usize>> = pieces
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let p = p.as_ref();
                let special = p.starts_with('<') && p.ends_with('>');
                if p.chars().count() == 1 || special {
                    return vec![lower_id[i]];
                }
                let chars: Option<Vec<usize>> = p
                    .chars()
                    .map(|c| ids.get(c.to_string().as_str()).map(|&id| lower_id[id]))
                    .collect();
                chars.unwrap_or_else(|| vec![lower_id[i]])
            })
            .collect();
        let longest = split.iter().map(Vec::len).max().unwrap_or(1);
        let mut by_split: HashMap<Vec<usize>, Vec<usize>> = HashMap::new();
        for (i, s) in split.iter().enumerate() {
            by_split.entry(s.clone()).or_default().push(i);
        }
        Self {
            split,
            alternatives,
            by_split,
            longest,
        }
    }

    /// The number of characters in each token. And for each character, every
    /// `(token id, length)` that ends there: the character itself, its other cases, then
    /// longer tokens.
    fn representations(&self, tokens: &[usize]) -> (Vec<usize>, Vec<Vec<(usize, usize)>>) {
        let lengths: Vec<usize> = tokens.iter().map(|&t| self.split[t].len()).collect();
        let chars: Vec<usize> = tokens.iter().flat_map(|&t| self.split[t].clone()).collect();
        let groups = (0..chars.len())
            .map(|i| {
                let mut group: Vec<(usize, usize)> = self.alternatives[&chars[i]]
                    .iter()
                    .map(|&t| (t, 1))
                    .collect();
                for start in i.saturating_sub(self.longest)..i {
                    if let Some(merged) = self.by_split.get(&chars[start..=i]) {
                        group.extend(merged.iter().map(|&t| (t, i - start + 1)));
                    }
                }
                group
            })
            .collect();
        (lengths, groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bonus(h: &Hotwords, state: usize, vocab: usize) -> Vec<f32> {
        let mut out = vec![0.0; vocab];
        h.add_bonus(state, 1.0, &mut out);
        out
    }

    #[test]
    fn empty_list_is_none() {
        assert!(Hotwords::new(&[]).is_none());
        assert!(Hotwords::new(&[vec![]]).is_none());
    }

    #[test]
    fn full_phrase_keeps_its_bonus() {
        let h = Hotwords::new(&[vec![1, 2, 3]]).unwrap();
        let depth = |d: f32| 2.0 + (d + 1.0).ln();
        let (b1, s) = h.step(0, 1);
        let (b2, s) = h.step(s, 2);
        let (b3, s) = h.step(s, 3);
        assert_eq!(b1, 1.0);
        assert!((b2 - depth(1.0)).abs() < 1e-6);
        assert!((b3 - depth(2.0)).abs() < 1e-6);
        // After a finished phrase it goes back to the start and keeps the bonus.
        let (b4, s) = h.step(s, 7);
        assert_eq!((b4, s), (0.0, 0));
    }

    #[test]
    fn broken_phrase_is_taken_back() {
        let h = Hotwords::new(&[vec![1, 2, 3]]).unwrap();
        let (b1, s) = h.step(0, 1);
        let (b2, s) = h.step(s, 2);
        let (b3, s) = h.step(s, 9);
        assert!((b1 + b2 + b3).abs() < 1e-5);
        assert_eq!(s, 0);
    }

    #[test]
    fn fail_link_jumps_to_other_phrase() {
        // "1 2 4" breaks off at 4, but "2 4" is a phrase too.
        let h = Hotwords::new(&[vec![1, 2, 3], vec![2, 4]]).unwrap();
        let (_, s) = h.step(0, 1);
        let (_, s) = h.step(s, 2);
        let (b, _) = h.step(s, 4);
        let (_, t) = h.step(0, 2);
        let (b_direct, _) = h.step(t, 4);
        // Take back "1 2", give "2" again, then "4".
        let back = -(1.0 + 2.0 + 2f32.ln()) + 1.0;
        assert!((b - (back + b_direct)).abs() < 1e-5, "{b}");
    }

    /// Tiny tokenizer: single characters, upper and lower, and a few merged pieces.
    fn spelling() -> Spelling {
        let pieces = [
            "<unk>",
            "\u{2581}",
            "a",
            "b",
            "c",
            "A",
            "B",
            "C",
            "\u{2581}a",
            "\u{2581}A",
            "ab",
            "\u{2581}ab",
            "\u{2581}Ab",
        ];
        Spelling::new(&pieces)
    }

    fn walk(h: &Hotwords, tokens: &[usize]) -> f32 {
        let mut state = 0;
        let mut total = 0.0;
        for &t in tokens {
            let (b, next) = h.step(state, t);
            total += b;
            state = next;
        }
        total
    }

    #[test]
    fn any_case_and_split_gets_the_same_bonus() {
        // Phrase "abc", given in lowercase as ["\u{2581}ab", "c"].
        let h = Hotwords::case_insensitive(&[vec![11, 4]], &spelling()).unwrap();
        let full = walk(&h, &[11, 4]);
        assert!(full > 0.0);
        for tokens in [
            vec![12, 4],      // "\u{2581}Ab" "c"
            vec![12, 7],      // "\u{2581}Ab" "C"
            vec![9, 3, 4],    // "\u{2581}A" "b" "c"
            vec![1, 5, 6, 7], // "\u{2581}" "A" "B" "C"
            vec![8, 3, 7],    // "\u{2581}a" "b" "C"
        ] {
            assert!((walk(&h, &tokens) - full).abs() < 1e-5, "{tokens:?}");
        }
        // The phrase stops halfway, so the bonus is taken back.
        assert!(walk(&h, &[12, 2]).abs() < 1e-5);
    }

    #[test]
    fn add_bonus_matches_step() {
        let plain = Hotwords::new(&[vec![1, 2, 3], vec![2, 4], vec![5]]).unwrap();
        let any_case = Hotwords::case_insensitive(&[vec![11, 4], vec![8]], &spelling()).unwrap();
        for h in [plain, any_case] {
            for state in 0..h.num_states() {
                let all = bonus(&h, state, 13);
                for (token, &b) in all.iter().enumerate() {
                    assert_eq!(b, h.step(state, token).0, "state {state} token {token}");
                }
            }
        }
    }

    #[test]
    fn pick_follows_the_phrase() {
        let h = Hotwords::new(&[vec![1, 2]]).unwrap();
        // Token 3 is ahead by 0.5, but the bonus of 1.0 for token 1 wins.
        let (token, state) = h.pick(0, 1.0, &[0.0, 1.0, 0.0, 1.5]);
        assert_eq!(token, 1);
        assert_eq!(state, h.step(0, 1).1);
        // With alpha 0.25 the bonus is too small.
        assert_eq!(h.pick(0, 0.25, &[0.0, 1.0, 0.0, 1.5]).0, 3);
        // On a tie the first token wins, as in torch.
        assert_eq!(h.pick(0, 0.0, &[0.0, 2.0, 2.0]).0, 1);
    }

    #[test]
    fn phrases_are_lowercased_and_normalized() {
        let pieces = ["<unk>", "\u{2581}", "e", "\u{e9}", "\u{2581}\u{e9}", "x"];
        let vocab = SentencePieceVocab::from_bpe_pieces(pieces.map(String::from).to_vec());
        // "\u{c9}" and "E" with a combining accent both become "\u{2581}\u{e9}".
        let composed = Hotwords::from_phrases(&["\u{c9}"], &vocab).unwrap();
        let combining = Hotwords::from_phrases(&["E\u{301}"], &vocab).unwrap();
        assert!(composed.step(0, 4).0 > 0.0);
        assert_eq!(composed.step(0, 4), combining.step(0, 4));
    }

    #[test]
    fn unknown_characters_count_as_spaces() {
        let pieces = ["<unk>", "\u{2581}", "t", "f", "\u{2581}tf"];
        let vocab = SentencePieceVocab::from_bpe_pieces(pieces.map(String::from).to_vec());
        let dashed = Hotwords::from_phrases(&["TF-TF"], &vocab).unwrap();
        let spaced = Hotwords::from_phrases(&["tf tf"], &vocab).unwrap();
        assert_eq!(dashed.step(0, 0).0, 0.0);
        let (b1, s) = dashed.step(0, 4);
        assert!(b1 > 0.0);
        assert_eq!(dashed.step(s, 4), spaced.step(spaced.step(0, 4).1, 4));
    }
}
