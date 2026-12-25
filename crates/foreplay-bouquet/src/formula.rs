// SPDX-License-Identifier: MPL-2.0
//! Rules in a person's own words: `slope < 20 and noise(30) > 0.4`.
//!
//! A formula is read once and then asked at every place. It works on ranges and not on numbers,
//! which gives two answers for one evaluator: what it is at a place, and the most it can ever be
//! anywhere. The second is how far a thing must look for neighbours.
//!
//! True is 1 and false is 0, so `(slope < 20) * 2` is a formula too.

use crate::Matter;

/// From and to. The two are the same for something that is known.
pub type Range = [f32; 2];

/// Something a formula asks about a place.
#[derive(Clone, Debug, PartialEq)]
pub enum Read {
    /// Metres above the sea or the bottom of the map.
    Height,
    /// Degrees.
    Slope,
    /// Metres of water, 0 on dry land.
    Depth,
    /// Metres in from the edge of the patch.
    Edge,
    /// Metres to the nearest road or trail.
    Road,
    /// Metres to the nearest thing that came before, 4 and more all count as far.
    Gap,
    X,
    Z,
    /// 0 to 1, another at every place.
    Chance,
    /// Degrees, for the way things face.
    Downhill,
    ToRoad,
    On(Matter),
    /// Clouds of about so many metres, 0 to 1. The second number gives other clouds.
    Noise(f32, u32),
    /// Metres to another patch by its name, below zero inside it.
    To(String),
}

/// What to write, and what it says.
pub const WORDS: &[(&str, &str)] = &[
    ("height", "metres above the sea"),
    ("slope", "steepness in degrees, 0 is level"),
    ("depth", "metres of water, 0 on land"),
    ("edge", "metres in from the edge of what you drew"),
    ("road", "metres to the nearest road or trail"),
    ("gap", "metres to the nearest bigger thing, up to 4"),
    ("x", "metres to the east of the middle of the map"),
    ("z", "metres to the south of the middle of the map"),
    ("chance", "0 to 1, another for each one"),
    ("downhill", "the way down, for facing"),
    ("to_road", "the way to the nearest road, for facing"),
    ("soil", "true on that ground; also sand, rock, gravel, snow, way"),
    ("noise(30)", "clouds 30 m wide, 0 to 1; noise(30, 2) gives other ones"),
    ("to(\"Name\")", "metres to another patch, below 0 inside it"),
    ("in(\"Name\")", "true inside another patch"),
    ("if(a, b, c)", "b where a is true, else c"),
    ("smooth(a, b, x)", "0 up to a, 1 from b on, gently between"),
    ("min max abs sqrt sin cos", "as in school, angles in degrees"),
    ("+ - * / < > = and or not", "to put them together"),
];

const PLAIN: &[(&str, Read)] = &[
    ("height", Read::Height),
    ("slope", Read::Slope),
    ("depth", Read::Depth),
    ("edge", Read::Edge),
    ("road", Read::Road),
    ("gap", Read::Gap),
    ("x", Read::X),
    ("z", Read::Z),
    ("chance", Read::Chance),
    ("downhill", Read::Downhill),
    ("to_road", Read::ToRoad),
    ("soil", Read::On(Matter::Soil)),
    ("sand", Read::On(Matter::Sand)),
    ("rock", Read::On(Matter::Rock)),
    ("gravel", Read::On(Matter::Gravel)),
    ("snow", Read::On(Matter::Snow)),
    ("way", Read::On(Matter::Way)),
];

const CALLS: &[&str] = &["noise", "to", "in", "if", "smooth", "min", "max", "abs", "sqrt", "sin", "cos"];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Less,
    /// Less or the same.
    Upto,
    Same,
    Differs,
    And,
    Or,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fun {
    Not,
    Abs,
    Sqrt,
    Sin,
    Cos,
}

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Number(f32),
    Read(Read),
    Two(Op, Box<[Self; 2]>),
    One(Fun, Box<Self>),
    If(Box<[Self; 3]>),
    Smooth(Box<[Self; 3]>),
}

/// A formula that was understood.
#[derive(Clone, Debug, PartialEq)]
pub struct Formula(Node);

/// Longer than anybody writes, and short enough that nothing breaks.
const LONGEST: usize = 2000;
const DEEPEST: usize = 250;

impl Formula {
    /// Reads a formula. An empty text is none.
    ///
    /// # Errors
    /// What is wrong with it, in words for a person.
    pub fn read(text: &str) -> Result<Option<Self>, String> {
        if text.trim().is_empty() {
            return Ok(None);
        }
        if text.len() > LONGEST {
            return Err("This is too long".into());
        }
        let mut p = Parser { words: words(text)?, at: 0, deep: 0 };
        let n = p.any()?;
        match p.next() {
            None => Ok(Some(Self(n))),
            Some(Word::Close) => Err("There is a ) too many".into()),
            Some(w) => Err(format!("I did not expect {} here", w.shown())),
        }
    }

    /// The names of the other patches it asks about.
    #[must_use]
    pub fn patches(&self) -> Vec<&str> {
        fn walk<'a>(n: &'a Node, out: &mut Vec<&'a str>) {
            match n {
                Node::Read(Read::To(name)) => out.push(name),
                Node::Two(_, a) => a.iter().for_each(|n| walk(n, out)),
                Node::If(a) | Node::Smooth(a) => a.iter().for_each(|n| walk(n, out)),
                Node::One(_, a) => walk(a, out),
                _ => {}
            }
        }
        let mut out = Vec::new();
        walk(&self.0, &mut out);
        out
    }

    /// Its value where `read` knows everything.
    pub fn at(&self, read: &dyn Fn(&Read) -> f32) -> f32 {
        eval(&self.0, &|r| [read(r); 2])[0]
    }

    /// The least and the most it can be anywhere.
    #[must_use]
    pub fn reach(&self) -> Range {
        eval(&self.0, &|r| match r {
            Read::Height | Read::Edge | Read::Road | Read::X | Read::Z | Read::To(_) => [f32::NEG_INFINITY, f32::INFINITY],
            Read::Gap => [f32::NEG_INFINITY, 4.0],
            Read::Slope => [0.0, 90.0],
            Read::Depth => [0.0, f32::INFINITY],
            Read::Downhill | Read::ToRoad => [-180.0, 180.0],
            Read::Chance | Read::On(_) | Read::Noise(..) => [0.0, 1.0],
        })
    }
}

/// Nothing is ever "not a number": it is 0 then.
const fn known(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v }
}

const fn truth(v: f32) -> bool {
    v >= 0.5
}

fn number(b: bool) -> f32 {
    f32::from(u8::from(b))
}

fn corners([a, b]: [Range; 2], f: impl Fn(f32, f32) -> f32) -> Range {
    let all = [f(a[0], b[0]), f(a[0], b[1]), f(a[1], b[0]), f(a[1], b[1])].map(known);
    [all.into_iter().fold(f32::INFINITY, f32::min), all.into_iter().fold(f32::NEG_INFINITY, f32::max)]
}

fn eval(n: &Node, read: &dyn Fn(&Read) -> Range) -> Range {
    match n {
        Node::Number(v) => [*v; 2],
        Node::Read(r) => read(r).map(known),
        Node::One(f, a) => {
            let [lo, hi] = eval(a, read);
            let wave = |f: fn(f32) -> f32| {
                if lo == hi { [known(f(lo.to_radians())); 2] } else { [-1.0, 1.0] }
            };
            match f {
                Fun::Not => [number(!truth(hi)), number(!truth(lo))],
                Fun::Abs if lo <= 0.0 && hi >= 0.0 => [0.0, hi.max(-lo)],
                Fun::Abs => [lo.abs().min(hi.abs()), lo.abs().max(hi.abs())],
                Fun::Sqrt => [lo.max(0.0).sqrt(), hi.max(0.0).sqrt()],
                Fun::Sin => wave(f32::sin),
                Fun::Cos => wave(f32::cos),
            }
        }
        Node::Two(op, ab) => {
            let two = [eval(&ab[0], read), eval(&ab[1], read)];
            let [a, b] = two;
            match op {
                Op::Add => [known(a[0] + b[0]), known(a[1] + b[1])],
                Op::Sub => [known(a[0] - b[1]), known(a[1] - b[0])],
                Op::Mul => corners(two, |x, y| x * y),
                Op::Div if b[0] != b[1] && b[0] <= 0.0 && b[1] >= 0.0 => [f32::NEG_INFINITY, f32::INFINITY],
                Op::Div => corners(two, |x, y| x / y),
                Op::Less => [number(a[1] < b[0]), number(a[0] < b[1])],
                Op::Upto => [number(a[1] <= b[0]), number(a[0] <= b[1])],
                Op::Same | Op::Differs => {
                    let near = |x: f32, y: f32| x == y || (x - y).abs() < 1.0e-3;
                    let sure = a[0] == a[1] && b[0] == b[1] && near(a[0], b[0]);
                    let may = near(a[0], b[1]) || near(a[1], b[0]) || a[0] <= b[1] && b[0] <= a[1];
                    if *op == Op::Same { [number(sure), number(may)] } else { [number(!may), number(!sure)] }
                }
                Op::And => [number(truth(a[0]) && truth(b[0])), number(truth(a[1]) && truth(b[1]))],
                Op::Or => [number(truth(a[0]) || truth(b[0])), number(truth(a[1]) || truth(b[1]))],
                Op::Min => [a[0].min(b[0]), a[1].min(b[1])],
                Op::Max => [a[0].max(b[0]), a[1].max(b[1])],
            }
        }
        Node::If(all) => {
            let [lo, hi] = eval(&all[0], read).map(truth);
            if lo == hi {
                return eval(&all[if lo { 1 } else { 2 }], read);
            }
            let (a, b) = (eval(&all[1], read), eval(&all[2], read));
            [a[0].min(b[0]), a[1].max(b[1])]
        }
        Node::Smooth(all) => {
            let [a, b, x] = [0, 1, 2].map(|i| eval(&all[i], read));
            if a[0] != a[1] || b[0] != b[1] {
                return [0.0, 1.0];
            }
            let at = |x: f32| {
                let t = if a[0] == b[0] { number(x >= a[0]) } else { known((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0) };
                t * t * (3.0 - 2.0 * t)
            };
            let (p, q) = (at(x[0]), at(x[1]));
            [p.min(q), p.max(q)]
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Word {
    Number(f32),
    Name(String),
    Text(String),
    Op(Op),
    /// `>` and `>=`: the other way round.
    More,
    From,
    Not,
    Open,
    Close,
    Comma,
}

impl Word {
    fn shown(&self) -> String {
        match self {
            Self::Number(n) => n.to_string(),
            Self::Name(n) => format!("\"{n}\""),
            Self::Text(t) => format!("the name \"{t}\""),
            Self::Op(o) => format!(
                "\"{}\"",
                match o {
                    Op::Add => "+",
                    Op::Sub => "-",
                    Op::Mul => "*",
                    Op::Div => "/",
                    Op::Less => "<",
                    Op::Upto => "<=",
                    Op::Same => "=",
                    Op::Differs => "!=",
                    Op::And => "and",
                    Op::Or => "or",
                    Op::Min => "min",
                    Op::Max => "max",
                }
            ),
            Self::More => "\">\"".into(),
            Self::From => "\">=\"".into(),
            Self::Not => "\"not\"".into(),
            Self::Open => "\"(\"".into(),
            Self::Close => "\")\"".into(),
            Self::Comma => "\",\"".into(),
        }
    }
}

fn words(text: &str) -> Result<Vec<Word>, String> {
    let mut out = Vec::new();
    let mut c = text.chars().peekable();
    while let Some(&first) = c.peek() {
        if first.is_ascii_digit() || first == '.' {
            let mut n = String::new();
            while let Some(d) = c.next_if(|d| d.is_ascii_digit() || *d == '.') {
                n.push(d);
            }
            out.push(Word::Number(n.parse().map_err(|_| format!("{n} is not a number"))?));
            continue;
        }
        if first.is_alphabetic() || first == '_' {
            let mut n = String::new();
            while let Some(d) = c.next_if(|d| d.is_alphanumeric() || *d == '_') {
                n.extend(d.to_lowercase());
            }
            out.push(match n.as_str() {
                "and" => Word::Op(Op::And),
                "or" => Word::Op(Op::Or),
                "not" => Word::Not,
                _ => Word::Name(n),
            });
            continue;
        }
        c.next();
        let same = |c: &mut std::iter::Peekable<std::str::Chars<'_>>| c.next_if_eq(&'=').is_some();
        out.push(match first {
            _ if first.is_whitespace() => continue,
            '"' | '“' | '”' => {
                let t: String = c.by_ref().take_while(|d| !matches!(d, '"' | '“' | '”')).collect();
                Word::Text(t)
            }
            '+' => Word::Op(Op::Add),
            '-' | '−' => Word::Op(Op::Sub),
            '*' | '×' => Word::Op(Op::Mul),
            '/' | '÷' => Word::Op(Op::Div),
            '<' if same(&mut c) => Word::Op(Op::Upto),
            '<' => Word::Op(Op::Less),
            '>' if same(&mut c) => Word::From,
            '>' => Word::More,
            '=' => {
                same(&mut c);
                Word::Op(Op::Same)
            }
            '!' if same(&mut c) => Word::Op(Op::Differs),
            '(' => Word::Open,
            ')' => Word::Close,
            ',' => Word::Comma,
            other => return Err(format!("I don't know the sign {other}")),
        });
    }
    Ok(out)
}

struct Parser {
    words: Vec<Word>,
    at: usize,
    deep: usize,
}

fn two(op: Op, a: Node, b: Node) -> Node {
    Node::Two(op, Box::new([a, b]))
}

impl Parser {
    fn next(&mut self) -> Option<Word> {
        let w = self.words.get(self.at).cloned();
        self.at += 1;
        w
    }
    fn have(&mut self, w: &Word) -> bool {
        let is = self.words.get(self.at) == Some(w);
        self.at += usize::from(is);
        is
    }

    /// A chain of parts of the next kind with these signs between them.
    fn chain(&mut self, signs: &[Op], part: fn(&mut Self) -> Result<Node, String>) -> Result<Node, String> {
        let mut n = part(self)?;
        while let Some(Word::Op(o)) = self.words.get(self.at).filter(|w| matches!(w, Word::Op(o) if signs.contains(o))).cloned() {
            self.at += 1;
            // a long chain is a deep tree too
            self.deeper()?;
            n = two(o, n, part(self)?);
        }
        Ok(n)
    }

    fn deeper(&mut self) -> Result<(), String> {
        self.deep += 1;
        if self.deep > DEEPEST { Err("This has too many parts".into()) } else { Ok(()) }
    }

    fn any(&mut self) -> Result<Node, String> {
        self.chain(&[Op::Or], |p| p.chain(&[Op::And], Self::compare))
    }

    fn compare(&mut self) -> Result<Node, String> {
        if self.have(&Word::Not) {
            self.deeper()?;
            return Ok(Node::One(Fun::Not, Box::new(self.compare()?)));
        }
        let mut a = self.sum()?;
        let mut all: Option<Node> = None;
        // "5 < slope < 20" means what it looks like
        loop {
            let (op, turned) = match self.words.get(self.at) {
                Some(Word::Op(o @ (Op::Less | Op::Upto | Op::Same | Op::Differs))) => (*o, false),
                Some(Word::More) => (Op::Less, true),
                Some(Word::From) => (Op::Upto, true),
                _ => return Ok(all.unwrap_or(a)),
            };
            self.at += 1;
            self.deeper()?;
            let b = self.sum()?;
            let one = if turned { two(op, b.clone(), a) } else { two(op, a, b.clone()) };
            all = Some(match all {
                Some(before) => two(Op::And, before, one),
                None => one,
            });
            a = b;
        }
    }

    fn sum(&mut self) -> Result<Node, String> {
        self.chain(&[Op::Add, Op::Sub], |p| p.chain(&[Op::Mul, Op::Div], Self::one))
    }

    fn one(&mut self) -> Result<Node, String> {
        self.deeper()?;
        let short = || "Something is missing at the end".to_string();
        let w = self.next().ok_or_else(short)?;
        Ok(match w {
            Word::Number(n) => Node::Number(n),
            Word::Op(Op::Sub) => two(Op::Sub, Node::Number(0.0), self.one()?),
            Word::Not => Node::One(Fun::Not, Box::new(self.one()?)),
            Word::Open => {
                let n = self.any()?;
                if !self.have(&Word::Close) {
                    return Err("A ( is never closed".into());
                }
                n
            }
            Word::Name(name) => {
                if let Some((_, r)) = PLAIN.iter().find(|p| p.0 == name) {
                    return Ok(Node::Read(r.clone()));
                }
                if CALLS.contains(&name.as_str()) {
                    return self.call(&name);
                }
                return Err(unknown(&name));
            }
            other => return Err(format!("I did not expect {} here", other.shown())),
        })
    }

    fn call(&mut self, name: &str) -> Result<Node, String> {
        if !self.have(&Word::Open) {
            return Err(format!("\"{name}\" needs brackets after it, such as {}", sample(name)));
        }
        if matches!(name, "to" | "in") {
            let Some(Word::Text(patch) | Word::Name(patch)) = self.next() else {
                return Err(format!("\"{name}\" needs the name of a patch, such as {}", sample(name)));
            };
            if !self.have(&Word::Close) {
                return Err(format!("Put the name in quotes, such as {}", sample(name)));
            }
            let away = Node::Read(Read::To(patch));
            return Ok(if name == "to" { away } else { two(Op::Upto, away, Node::Number(0.0)) });
        }
        let mut all = vec![self.any()?];
        while self.have(&Word::Comma) {
            all.push(self.any()?);
        }
        if !self.have(&Word::Close) {
            return Err(format!("The ( after \"{name}\" is never closed"));
        }
        let wrong = || format!("\"{name}\" is written like this: {}", sample(name));
        let n = all.len();
        let mut all = all.into_iter();
        let mut arg = || all.next().ok_or_else(wrong);
        let one = |f: Fun, n: Node| Node::One(f, Box::new(n));
        let (from, upto) = match name {
            "noise" => (1, 2),
            "if" | "smooth" => (3, 3),
            "min" | "max" => (2, 16),
            _ => (1, 1),
        };
        if !(from..=upto).contains(&n) {
            return Err(wrong());
        }
        Ok(match name {
            "noise" => match (arg()?, arg().unwrap_or(Node::Number(0.0))) {
                (Node::Number(m), Node::Number(k)) => Node::Read(Read::Noise(m.max(0.05), k as u32)),
                _ => return Err(wrong()),
            },
            "if" => Node::If(Box::new([arg()?, arg()?, arg()?])),
            "smooth" => Node::Smooth(Box::new([arg()?, arg()?, arg()?])),
            "min" | "max" => {
                let op = if name == "min" { Op::Min } else { Op::Max };
                let first = arg()?;
                all.fold(first, |a, b| two(op, a, b))
            }
            "abs" => one(Fun::Abs, arg()?),
            "sqrt" => one(Fun::Sqrt, arg()?),
            "sin" => one(Fun::Sin, arg()?),
            _ => one(Fun::Cos, arg()?),
        })
    }
}

fn sample(name: &str) -> &'static str {
    match name {
        "noise" => "noise(30)",
        "to" => "to(\"River\")",
        "in" => "in(\"River\")",
        "if" => "if(slope < 20, 1, 0.2)",
        "smooth" => "smooth(10, 40, height)",
        "min" => "min(slope, 20)",
        "max" => "max(slope, 20)",
        "abs" => "abs(x)",
        "sqrt" => "sqrt(edge)",
        "sin" => "sin(x * 10)",
        _ => "cos(x * 10)",
    }
}

/// Says so, and which word it may have been.
fn unknown(name: &str) -> String {
    let all = PLAIN.iter().map(|p| p.0).chain(CALLS.iter().copied());
    let near = all.map(|w| (apart(name, w), w)).min().filter(|(d, w)| *d <= 2 && *d < w.len());
    match near {
        Some((_, w)) => format!("I don't know \"{name}\". Did you mean \"{w}\"?"),
        None => format!("I don't know \"{name}\""),
    }
}

/// How many letters are different.
fn apart(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, c) in a.chars().enumerate() {
        let mut slant = row[0];
        row[0] = i + 1;
        for (j, d) in b.iter().enumerate() {
            let next = (slant + usize::from(c != *d)).min(row[j] + 1).min(row[j + 1] + 1);
            slant = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> f32 {
        let f = Formula::read(text).unwrap().unwrap();
        f.at(&|r| match r {
            Read::Slope => 12.0,
            Read::Height => 30.0,
            Read::Noise(m, k) => m / 100.0 + *k as f32,
            Read::To(n) if n == "Old river" => -2.0,
            Read::On(Matter::Rock) => 1.0,
            _ => 0.0,
        })
    }

    #[test]
    fn formulas_mean_what_they_say() {
        for (text, is) in [
            ("1 + 2 * 3", 7.0),
            ("-(1 + 2) * 3", -9.0),
            ("10 - 4 - 3", 3.0),
            ("slope < 20 and noise(30) > 0.4", 0.0),
            ("Slope < 20 and noise(50) > 0.4", 1.0),
            ("slope > 20 or height >= 30", 1.0),
            ("not slope > 20", 1.0),
            ("5 < slope < 12", 0.0),
            ("5 < slope <= 12", 1.0),
            ("not (rock and in(\"Old river\"))", 0.0),
            ("if(rock, 2, 3) + to(\"Old river\")", 0.0),
            ("smooth(20, 40, height)", 0.5),
            ("max(1, 5, 3) - min(4, 2)", 3.0),
            ("sin(30) * 2", 1.0),
            ("noise(10, 3)", 3.1),
            ("0 / 0 + sqrt(0 - 4) + abs(0 - 4)", 4.0),
            ("(slope < 20) * 2", 2.0),
            ("sand", 0.0),
        ] {
            assert!((at(text) - is).abs() < 1.0e-5, "{text} is {}", at(text));
        }
        assert_eq!(Formula::read("  "), Ok(None));
        assert_eq!(Formula::read("to(\"a\") + in(b)").unwrap().unwrap().patches(), ["a", "b"]);
    }

    #[test]
    fn mistakes_are_told_in_words() {
        for (text, says) in [
            ("slop < 20", "Did you mean \"slope\"?"),
            ("slope <", "missing at the end"),
            ("(slope < 3", "never closed"),
            ("slope < 3)", "too many"),
            ("slope 3", "did not expect 3"),
            ("noise", "noise(30)"),
            ("noise(slope)", "noise(30)"),
            ("smooth(1, 2)", "smooth(10, 40, height)"),
            ("in(Old river)", "in quotes"),
            ("slope # 3", "sign #"),
            ("1.2.3", "not a number"),
        ] {
            let e = Formula::read(text).unwrap_err();
            assert!(e.contains(says), "{text}: {e}");
        }
        // nobody writes these, but nothing may fall over
        assert!(Formula::read(&"(".repeat(1900)).is_err());
        assert!(Formula::read(&"-".repeat(1900)).is_err());
        assert!(Formula::read(&"not ".repeat(480)).is_err());
        assert!(Formula::read(&"1+".repeat(900)).is_err());
    }

    #[test]
    fn the_most_it_can_be_is_never_less_than_what_it_is() {
        for text in [
            "0.5 + noise(20)",
            "if(slope < 10, 2, 0.5)",
            "smooth(0, 50, height) * 3 - chance",
            "2 - abs(sin(x * 4)) / 2",
            "1 / (0.5 + slope)",
            "1 / slope",
            "min(2, max(0.3, height / 20)) * (rock = 1)",
            "x != 3 and not z < 4",
        ] {
            let f = Formula::read(text).unwrap().unwrap();
            let [lo, hi] = f.reach();
            for i in 0..4000u32 {
                let v = |k: u32| ((i * 7919 + k * 104_729) % 1000) as f32 / 999.0;
                let is = f.at(&|r| match r {
                    Read::Slope => 90.0 * v(1),
                    Read::Height => 200.0 * v(2) - 20.0,
                    Read::X => 900.0 * v(3) - 450.0,
                    Read::Z => 9.0 * v(4),
                    Read::On(_) => v(5).round(),
                    _ => v(6),
                });
                assert!(lo - 1.0e-4 <= is && is <= hi + 1.0e-4, "{text}: {is} is not in {lo}..{hi}");
            }
        }
        let most = |t: &str| Formula::read(t).unwrap().unwrap().reach()[1];
        assert_eq!(most("0.5 + noise(20)"), 1.5);
        assert_eq!(most("if(slope < 10, 2, 0.5)"), 2.0);
    }
}
