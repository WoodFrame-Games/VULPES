//! Deterministic Russian SFT prompt generator: topics, stories, arithmetic,
//! language, how-to, comparisons and everyday advice. Output is a prompts.jsonl
//! (`{"prompt": "..."}` per line) for `vulpes corpus gen`.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::json::quote;

const TOPICS: &[&str] = &[
    "космос", "Солнце", "Луна", "звёзды", "планета Земля", "вода", "огонь", "воздух", "лес", "река",
    "море", "гора", "дождь", "снег", "ветер", "радуга", "кошка", "собака", "птица", "рыба", "медведь",
    "заяц", "лиса", "волк", "слон", "кит", "пчела", "бабочка", "дерево", "цветок", "гриб", "хлеб",
    "молоко", "яблоко", "книга", "школа", "учитель", "друг", "семья", "мама", "папа", "ребёнок", "город",
    "деревня", "дом", "мост", "дорога", "машина", "поезд", "самолёт", "корабль", "компьютер", "телефон",
    "интернет", "робот", "музыка", "картина", "спорт", "футбол", "шахматы", "зима", "весна", "лето",
    "осень", "утро", "ночь", "праздник", "Новый год", "день рождения", "сон", "смех", "доброта",
    "дружба", "помощь", "труд", "здоровье", "счастье",
];

const WORDS: &[&str] = &[
    "доброта", "дружба", "смелость", "честность", "забота", "радость", "мечта", "труд", "помощь",
    "вежливость", "терпение", "внимание", "память", "воображение", "любопытство", "спокойствие",
    "благодарность", "надежда", "уважение", "ответственность",
];

const HOWTO: &[&str] = &[
    "Как почистить зубы?", "Как приготовить бутерброд?", "Как перейти дорогу?", "Как помочь другу?",
    "Как научиться читать?", "Как беречь природу?", "Как вести себя в гостях?", "Как экономить воду?",
    "Как сделать зарядку утром?", "Как ухаживать за кошкой?", "Как собрать портфель в школу?",
    "Как помириться с другом?", "Как вырастить растение из семечка?", "Как безопасно пользоваться интернетом?",
    "Как подготовиться к контрольной?", "Как заботиться о пожилых людях?", "Как не бояться темноты?",
    "Как разделить игрушки с другими детьми?", "Как правильно мыть руки?", "Как составить распорядок дня?",
];

const COMPARE: &[(&str, &str)] = &[
    ("кошка", "собака"), ("зима", "лето"), ("город", "деревня"), ("книга", "фильм"), ("река", "море"),
    ("Солнце", "Луна"), ("птица", "рыба"), ("машина", "поезд"), ("день", "ночь"), ("фрукт", "овощ"),
    ("дождь", "снег"), ("лес", "парк"), ("велосипед", "самокат"), ("школа", "детский сад"),
    ("врач", "учитель"), ("хлеб", "пирог"), ("компьютер", "телефон"), ("рисунок", "фотография"),
];

const SITUATIONS: &[&str] = &[
    "потерялся в незнакомом городе", "друг обиделся", "не получается решить задачу", "идёт дождь, а зонта нет",
    "стало скучно", "страшно выступать перед классом", "заболел", "потерял любимую игрушку",
    "поссорились два друга", "не хочется вставать утром", "забыл выучить стихотворение",
    "увидел бездомного котёнка", "получил плохую оценку", "хочется научиться плавать",
    "младший брат мешает заниматься", "нужно выбрать подарок маме",
];

const STORY_HEROES: &[&str] = &[
    "мальчик, который нашёл щенка", "девочка, которая научилась плавать", "котёнок, который потерялся в лесу",
    "робот, который захотел стать садовником", "зайчик, который боялся темноты", "птичка, которая не умела летать",
    "мальчик, который поделился обедом с другом", "девочка, которая посадила дерево", "пёс, который спас котёнка",
    "маленький дракон, который научился говорить «спасибо»", "снеговик, который мечтал увидеть лето",
    "муравей, который помогал друзьям", "девочка, которая читала книгу о звёздах",
    "мальчик, который построил скворечник", "кот, который любил музыку", "черепаха, которая не спешила",
];

const NAMES: &[&str] = &["Маша", "Петя", "Ваня", "Катя", "Миша", "Оля", "Саша", "Даша", "Коля", "Лена"];

fn lcg(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *state >> 33
}

pub fn build_ru_sft_prompts(count: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut push = |s: String, out: &mut Vec<String>, seen: &mut HashSet<String>| {
        if seen.insert(s.clone()) {
            out.push(s);
        }
    };
    // Round-robin over categories so every kind of task is represented.
    let mut rng = 0x5eed_1234u64;
    let mut ti = 0usize;
    let mut wi = 0usize;
    let mut hi = 0usize;
    let mut ci = 0usize;
    let mut si = 0usize;
    let mut sti = 0usize;
    let mut round = 0usize;
    while out.len() < count {
        let t = TOPICS[ti % TOPICS.len()];
        let w = WORDS[wi % WORDS.len()];
        let h = HOWTO[hi % HOWTO.len()];
        let (ca, cb) = COMPARE[ci % COMPARE.len()];
        let sit = SITUATIONS[si % SITUATIONS.len()];
        let hero = STORY_HEROES[sti % STORY_HEROES.len()];
        let name = NAMES[(lcg(&mut rng) as usize) % NAMES.len()];
        let a = 2 + (lcg(&mut rng) % 40) as i64;
        let b = 2 + (lcg(&mut rng) % 40) as i64;
        let c = 1 + (lcg(&mut rng) % 9) as i64;
        match round % 10 {
            0 => push(format!("Объясни ребёнку простыми словами, что такое «{}».", t), &mut out, &mut seen),
            1 => push(format!("Придумай короткую детскую историю про {}.", hero), &mut out, &mut seen),
            2 => push(format!("Сколько будет {} + {}? Объясни, как ты посчитал.", a, b), &mut out, &mut seen),
            3 => push(format!("Что значит слово «{}»? Приведи пример предложения.", w), &mut out, &mut seen),
            4 => push(h.to_string(), &mut out, &mut seen),
            5 => push(format!("Чем отличается {} от {}? Назови два-три отличия.", ca, cb), &mut out, &mut seen),
            6 => push(format!("Что делать, если {}? Дай простой совет.", sit), &mut out, &mut seen),
            7 => push(format!("Расскажи кратко и просто на тему «{}».", t), &mut out, &mut seen),
            8 => {
                let k = 1 + (lcg(&mut rng) % 8) as i64;
                push(format!("У {} было {} конфет, {} дал другу {}. Сколько конфет осталось?", name, a + b, name, b), &mut out, &mut seen);
                let _ = k;
            }
            _ => push(format!("Придумай предложение со словом «{}» и объясни его смысл.", w), &mut out, &mut seen),
        }
        ti += 1;
        wi += 1;
        hi += 1;
        ci += 1;
        si += 1;
        sti += 1;
        round += 1;
        if round > count * 20 {
            break;
        }
    }
    out.truncate(count);
    out
}

pub fn write_ru_sft_prompts(out_path: &Path, count: usize) -> Result<usize, String> {
    let prompts = build_ru_sft_prompts(count);
    if let Some(dir) = out_path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        }
    }
    let mut f = fs::File::create(out_path).map_err(|e| format!("create {}: {}", out_path.display(), e))?;
    for p in &prompts {
        writeln!(f, "{{\"prompt\": {}}}", quote(p)).map_err(|e| format!("write {}: {}", out_path.display(), e))?;
    }
    Ok(prompts.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_unique_prompts() {
        let p = build_ru_sft_prompts(200);
        assert_eq!(p.len(), 200);
        let uniq: HashSet<&String> = p.iter().collect();
        assert_eq!(uniq.len(), 200);
        assert!(p.iter().any(|s| s.contains("Сколько будет")));
        assert!(p.iter().any(|s| s.contains("Придумай короткую детскую историю")));
    }
}
