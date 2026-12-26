"""
Numbers, dates, times, money and units written out as words, so a voice can read them.

English, French, Spanish, Portuguese, German, Italian, Dutch and Polish use ``num2words``. Nigerian
Pidgin reads numbers in English; Swahili, Hausa and Igbo have their own rules here. Yoruba reads the
digits one by one: its number system is not implemented. Other languages are left as they are.
"""

import re
import unicodedata
from typing import Callable, Dict, List, Optional

_N2W = {"eng": "en", "fra": "fr", "spa": "es", "por": "pt_BR", "deu": "de", "ita": "it", "nld": "nl", "pol": "pl"}
SPOKEN_LANGUAGES = (*_N2W, "pcm", "swa", "hau", "ibo", "yor")
_COMMA_THOUSANDS = {"eng", "pcm", "swa", "hau", "ibo", "yor"}      # 1,200.50; the others write 1.200,50 or 1 200,50


# ─── Whole numbers in Swahili, Hausa, Igbo and Yoruba ──────────────────────────

def _swahili(n: int) -> str:
    ones = "sifuri moja mbili tatu nne tano sita saba nane tisa".split()
    tens = "_ kumi ishirini thelathini arobaini hamsini sitini sabini themanini tisini".split()
    parts: List[str] = []
    for size, name in ((10 ** 9, "bilioni"), (10 ** 6, "milioni"), (1000, "elfu"), (100, "mia")):
        if n >= size:
            parts.append(f"{name} {_swahili(n // size)}")
            n %= size
    if n >= 10:
        parts.append(tens[n // 10])
        n %= 10
    if n or not parts:
        parts.append(ones[n])
    return " ".join(parts[:-1]) + " na " + parts[-1] if len(parts) > 1 else parts[0]


def _hausa(n: int) -> str:
    ones = "sifili ɗaya biyu uku huɗu biyar shida bakwai takwas tara goma".split()
    tens = "_ goma ashirin talatin arba'in hamsin sittin saba'in tamanin casa'in".split()
    parts: List[str] = []
    for size, name in ((10 ** 9, "biliyan"), (10 ** 6, "miliyan"), (1000, "dubu"), (100, "ɗari")):
        if n >= size:
            parts.append(name if n // size == 1 else f"{name} {_hausa(n // size)}")
            n %= size
    if 10 < n < 20:
        parts.append(f"goma sha {ones[n - 10]}")
    elif n > 10:
        parts.append(tens[n // 10])
        if n % 10:
            parts.append(ones[n % 10])
    elif n or not parts:
        parts.append(ones[n])
    return " da ".join(parts)


def _igbo(n: int) -> str:
    ones = "efu otu abụọ atọ anọ ise isii asaa asatọ itoolu iri".split()
    parts: List[str] = []
    for size, name in ((10 ** 9, "ijeri"), (10 ** 6, "nde"), (1000, "puku"), (100, "narị")):
        if n >= size:
            parts.append(f"otu {name}" if n // size == 1 else f"{name} {_igbo(n // size)}")
            n %= size
    if n > 10:
        parts.append("iri" if n < 20 else f"iri {ones[n // 10]}")
        n %= 10
    if n or not parts:
        parts.append(ones[n])
    return " na ".join(parts)


_YORUBA = "òdo ọ̀kan èjì ẹ̀ta ẹ̀rin àrún ẹ̀fà èje ẹ̀jọ ẹ̀sán".split()

# ─── Words around the number ───────────────────────────────────────────────────

_MONTHS = {
    "eng": "January February March April May June July August September October November December",
    "fra": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
    "spa": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
    "por": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
    "deu": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember",
    "ita": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
    "nld": "januari februari maart april mei juni juli augustus september oktober november december",
    "swa": "Januari Februari Machi Aprili Mei Juni Julai Agosti Septemba Oktoba Novemba Desemba",
    "hau": "Janairu Fabrairu Maris Afrilu Mayu Yuni Yuli Agusta Satumba Oktoba Nuwamba Disamba",
}
_MONTHS["pol"] = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia"
_MONTHS["pcm"] = _MONTHS["eng"]
_DATE = {"spa": "{d} de {m} de {y}", "por": "{d} de {m} de {y}", "swa": "tarehe {d} {m} {y}"}

# one | several ("first form | 2 to 4 | 5 and more" in Polish); {} is where the number goes when it is not in front
_WORDS: Dict[str, Dict[str, str]] = {
    "eng": {"%": "percent", "$": "dollar|dollars", "€": "euro|euros", "£": "pound|pounds", "₦": "naira", "km/h": "kilometres per hour",
            "km": "kilometre|kilometres", "cm": "centimetre|centimetres", "mm": "millimetre|millimetres", "m": "metre|metres",
            "kg": "kilogram|kilograms", "g": "gram|grams", "mg": "milligram|milligrams", "l": "litre|litres", "ml": "millilitre|millilitres",
            "°C": "degree Celsius|degrees Celsius", "°F": "degree Fahrenheit|degrees Fahrenheit", "°": "degree|degrees", "-": "to", "&": "and"},
    "fra": {"%": "pour cent", "$": "dollar|dollars", "€": "euro|euros", "£": "livre|livres", "₦": "naira|nairas", "km/h": "kilomètres heure",
            "km": "kilomètre|kilomètres", "cm": "centimètre|centimètres", "mm": "millimètre|millimètres", "m": "mètre|mètres",
            "kg": "kilo|kilos", "g": "gramme|grammes", "mg": "milligramme|milligrammes", "l": "litre|litres", "ml": "millilitre|millilitres",
            "°C": "degré Celsius|degrés Celsius", "°F": "degré Fahrenheit|degrés Fahrenheit", "°": "degré|degrés", "-": "à", "&": "et"},
    "spa": {"%": "por ciento", "$": "dólar|dólares", "€": "euro|euros", "£": "libra|libras", "₦": "naira|nairas", "km/h": "kilómetros por hora",
            "km": "kilómetro|kilómetros", "cm": "centímetro|centímetros", "mm": "milímetro|milímetros", "m": "metro|metros",
            "kg": "kilo|kilos", "g": "gramo|gramos", "mg": "miligramo|miligramos", "l": "litro|litros", "ml": "mililitro|mililitros",
            "°C": "grado Celsius|grados Celsius", "°F": "grado Fahrenheit|grados Fahrenheit", "°": "grado|grados", "-": "a", "&": "y"},
    "por": {"%": "por cento", "$": "dólar|dólares", "€": "euro|euros", "£": "libra|libras", "₦": "naira|nairas", "km/h": "quilômetros por hora",
            "km": "quilômetro|quilômetros", "cm": "centímetro|centímetros", "mm": "milímetro|milímetros", "m": "metro|metros",
            "kg": "quilo|quilos", "g": "grama|gramas", "mg": "miligrama|miligramas", "l": "litro|litros", "ml": "mililitro|mililitros",
            "°C": "grau Celsius|graus Celsius", "°F": "grau Fahrenheit|graus Fahrenheit", "°": "grau|graus", "-": "a", "&": "e"},
    "deu": {"%": "Prozent", "$": "Dollar", "€": "Euro", "£": "Pfund", "₦": "Naira", "km/h": "Kilometer pro Stunde", "km": "Kilometer",
            "cm": "Zentimeter", "mm": "Millimeter", "m": "Meter", "kg": "Kilogramm", "g": "Gramm", "mg": "Milligramm", "l": "Liter",
            "ml": "Milliliter", "°C": "Grad Celsius", "°F": "Grad Fahrenheit", "°": "Grad", "-": "bis", "&": "und"},
    "ita": {"%": "per cento", "$": "dollaro|dollari", "€": "euro", "£": "sterlina|sterline", "₦": "naira", "km/h": "chilometri orari",
            "km": "chilometro|chilometri", "cm": "centimetro|centimetri", "mm": "millimetro|millimetri", "m": "metro|metri",
            "kg": "chilo|chili", "g": "grammo|grammi", "mg": "milligrammo|milligrammi", "l": "litro|litri", "ml": "millilitro|millilitri",
            "°C": "grado Celsius|gradi Celsius", "°F": "grado Fahrenheit|gradi Fahrenheit", "°": "grado|gradi", "-": "a", "&": "e"},
    "nld": {"%": "procent", "$": "dollar", "€": "euro", "£": "pond", "₦": "naira", "km/h": "kilometer per uur", "km": "kilometer",
            "cm": "centimeter", "mm": "millimeter", "m": "meter", "kg": "kilo", "g": "gram", "mg": "milligram", "l": "liter",
            "ml": "milliliter", "°C": "graad Celsius|graden Celsius", "°F": "graad Fahrenheit|graden Fahrenheit", "°": "graad|graden",
            "-": "tot", "&": "en"},
    "pol": {"%": "procent", "$": "dolar|dolary|dolarów", "€": "euro", "£": "funt|funty|funtów", "zł": "złoty|złote|złotych", "₦": "naira|nairy|nair",
            "km/h": "kilometr na godzinę|kilometry na godzinę|kilometrów na godzinę", "km": "kilometr|kilometry|kilometrów",
            "cm": "centymetr|centymetry|centymetrów", "mm": "milimetr|milimetry|milimetrów", "m": "metr|metry|metrów",
            "kg": "kilogram|kilogramy|kilogramów", "g": "gram|gramy|gramów", "mg": "miligram|miligramy|miligramów", "l": "litr|litry|litrów",
            "ml": "mililitr|mililitry|mililitrów", "°C": "stopień Celsjusza|stopnie Celsjusza|stopni Celsjusza",
            "°F": "stopień Fahrenheita|stopnie Fahrenheita|stopni Fahrenheita", "°": "stopień|stopnie|stopni", "-": "do", "&": "i"},
    "swa": {"%": "asilimia {}", "$": "dola {}", "€": "yuro {}", "£": "pauni {}", "₦": "naira {}", "km/h": "kilomita {} kwa saa", "km": "kilomita {}",
            "cm": "sentimita {}", "mm": "milimita {}", "m": "mita {}", "kg": "kilo {}", "g": "gramu {}", "mg": "miligramu {}", "l": "lita {}",
            "ml": "mililita {}", "°C": "nyuzi joto {}", "°": "nyuzi {}", "-": "hadi", "&": "na"},
    "hau": {"%": "kashi {} cikin ɗari", "$": "dala {}", "€": "yuro {}", "£": "fam {}", "₦": "naira {}", "km": "kilomita {}", "m": "mita {}",
            "kg": "kilo {}", "l": "lita {}", "-": "zuwa", "&": "da"},
    "ibo": {"%": "pasentị {}", "$": "dọla {}", "€": "yuro {}", "£": "paụnd {}", "₦": "naịra {}", "km": "kilomita {}", "m": "mita {}",
            "kg": "kilo {}", "l": "lita {}", "-": "ruo", "&": "na"},
    "yor": {"₦": "náírà {}", "$": "dọ́là {}", "&": "àti"},
}
_WORDS["pcm"] = {**_WORDS["eng"], "&": "and"}
_POINT = {"swa": "nukta", "hau": "ɗigo", "ibo": "ntụpọ", "pcm": "point"}
_MINUS = {"eng": "minus", "pcm": "minus", "deu": "minus", "pol": "minus", "nld": "min", "fra": "moins", "spa": "menos", "por": "menos",
          "ita": "meno", "swa": "hasi"}
_CENTS = {"spa": "con ", "por": "e ", "ita": "e "}                       # "tres euros con cincuenta"
# "$5 million" is said "five million dollars"
_SCALE = {"eng": r"thousand|million|billion|trillion", "pcm": r"thousand|million|billion|trillion", "fra": r"millions?|milliards?",
          "spa": r"millón|millones|mil millones", "por": r"mil|milhão|milhões|bilhão|bilhões", "deu": r"Millionen|Million|Milliarden|Milliarde",
          "ita": r"mila|milioni|milione|miliardi|miliardo", "nld": r"miljoen|miljard", "pol": r"tysięcy|tysiące|milionów|miliony|milion|miliardów|miliardy|miliard"}
_OF = {"fra": "de ", "spa": "de ", "por": "de ", "ita": "di "}
_ONE = {"fra": ("un", "une"), "spa": ("un", "una"), "por": ("um", "uma"), "deu": ("ein", "ein"), "ita": ("un", "una"), "nld": ("één", "één")}
_FEMININE = {"£"}

_NUM = r"\d{1,3}(?:[ \u00a0\u202f.,'’]\d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)?"
_UNIT = r"km/h|zł|°\s?[CF]|°|km|cm|mm|kg|mg|ml|m|g|l|%"


def _polish_form(n: int) -> int:
    return 0 if n == 1 else 1 if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else 2


class _Reader:
    def __init__(self, lang: str):
        self.lang, self.words = lang, _WORDS[lang]
        self.n2w: Optional[Callable[..., str]] = None
        if lang in _N2W:
            from num2words import num2words
            self.n2w = num2words

    def whole(self, n: int, to: str = "cardinal") -> str:
        if self.n2w:
            return self.n2w(n, lang=_N2W[self.lang], to=to).replace(",", "")
        if self.lang == "pcm":
            from olaverse.nlp.normalization import english_cardinal
            return english_cardinal(n)
        if self.lang == "yor":
            return self.digits(str(n))
        return {"swa": _swahili, "hau": _hausa, "ibo": _igbo}[self.lang](n)

    def digits(self, s: str) -> str:
        if self.lang == "yor":
            return " ".join(_YORUBA[int(c)] for c in s if c.isdigit())
        return " ".join(self.whole(int(c)) for c in s if c.isdigit())

    def split(self, s: str):
        """(whole part, decimals) of a number as this language writes it."""
        s = re.sub(r"[ \u00a0\u202f'’]", "", s)
        thousands, point = (",", ".") if self.lang in _COMMA_THOUSANDS else (".", ",")
        if re.fullmatch(rf"\d{{1,3}}(?:{re.escape(thousands)}\d{{3}})+(?:{re.escape(point)}\d+)?", s):
            s = s.replace(thousands, "")
        whole, _, dec = s.replace(",", ".").partition(".")
        return (whole, "") if not dec or "." in dec and not dec.replace(".", "") else (whole, dec.replace(".", ""))

    def number(self, s: str, year: bool = False) -> str:
        whole, dec = self.split(s)
        if len(whole) > 1 and whole[0] == "0" or len(whole) > 12:
            return self.digits(whole + dec)                  # a phone number or a code, not an amount
        if not dec:
            if year and self.lang in ("eng", "deu") and 1100 <= int(whole) < 2100 and not s.count(","):
                return self.whole(int(whole), "year")
            return self.whole(int(whole))
        point = _POINT.get(self.lang) or {"eng": "point", "fra": "virgule", "spa": "punto", "por": "vírgula", "deu": "Komma", "ita": "virgola",
                                          "nld": "komma", "pol": "przecinek"}.get(self.lang, "")
        # French, Spanish, Portuguese and Italian say 2,75 as "two comma seventy-five"
        after = self.whole(int(dec)) if self.lang in ("fra", "spa", "por", "ita") and len(dec) == 2 and dec[0] != "0" else self.digits(dec)
        return f"{self.whole(int(whole))} {point} {after}".replace("  ", " ")

    def with_unit(self, s: str, unit: str) -> str:
        unit = unit.replace(" ", "")
        word = self.words.get(unit)
        if word is None:
            return f"{self.number(s)} {unit}"
        said, (whole, dec) = self.number(s), self.split(s)
        if "{}" in word:
            return word.format(said)
        forms = word.split("|")
        one = whole == "1" and not dec
        if one and self.lang in _ONE:
            said = _ONE[self.lang][unit in _FEMININE]
        elif self.lang == "spa" and not dec and unit not in _FEMININE and unit != "%":
            said = re.sub("veintiuno$", "veintiún", re.sub(" uno$", " un", said))
        if len(forms) == 3:
            return f"{said} {forms[1 if dec else _polish_form(int(whole))]}"
        return f"{said} {forms[0 if one else -1]}"

    def money(self, s: str, sign: str, scale: str = "") -> str:
        word = self.words.get(sign, sign)
        if scale:
            if "{}" in word:
                return word.format(f"{self.number(s)} {scale}")
            of = "" if scale in ("mil", "mila") else _OF.get(self.lang, "")
            word = word.split("|")[-1]
            return f"{self.number(s)} {scale} {'d’' if of == 'de ' and self.lang == 'fra' and word[0] in 'aeiou' else of}{word}"
        whole, dec = self.split(s)
        if len(dec) == 2 and "{}" not in word:                  # $3.50: three dollars fifty
            kobo = " kobo" if sign == "₦" and self.lang in ("eng", "pcm") else ""
            cents = f" {_CENTS.get(self.lang, '')}{self.whole(int(dec))}{kobo}" if int(dec) else ""
            return self.with_unit(whole, sign) + cents
        return self.with_unit(s, sign)

    def date(self, day: int, month: int, year: Optional[int], before: str = "") -> Optional[str]:
        """``before`` is the word in front, which decides the ending in German."""
        if self.lang not in _MONTHS or not (1 <= day <= 31 and 1 <= month <= 12):
            return None
        name = _MONTHS[self.lang].split()[month - 1]
        if self.lang == "eng":
            d = f"{'' if before == 'the' else 'the '}{self.whole(day, 'ordinal')} of"
        elif self.lang == "deu":
            d = self.whole(day, "ordinal") + ("n" if before in ("am", "den", "dem", "vom", "zum", "beim") else "" if before in ("der", "das") else "r")
        elif self.lang == "pol":
            said = f"{self.polish(day, 'ego')} {name}"
            return f"{said} {self.polish(year, 'ego')} roku" if year else said
        else:
            d = {"fra": "premier", "ita": "primo", "por": "primeiro"}.get(self.lang, self.whole(day)) if day == 1 else self.whole(day)
        if self.lang == "swa" and before == "tarehe":
            d = "\0" + d
        form = _DATE.get(self.lang, "{d} {m} {y}")
        if not year:
            form = re.sub(r" (?:de )?{y}", "", form)
        return form.format(d=d, m=name, y=self.number(str(year), year=True) if year else "").replace("tarehe \0", "")

    def polish(self, n: int, ending: str) -> str:
        """A Polish ordinal in another form: dwunasty, dwunastego, dwunasta, dwunastej."""
        def bend(w: str) -> str:
            if w[-1] == "y":
                return w[:-1] + ending
            if w in ("drugi", "trzeci"):
                stem = w[:-1] if w == "drugi" and ending == "a" else w
                return stem + ending
            return w
        return " ".join(map(bend, self.whole(n, "ordinal").split()))

    def time(self, h: int, m: int, before: str = "") -> Optional[str]:
        if h > 24 or m > 59:
            return None
        a, b = self.whole(h), self.whole(m) if m else ""
        if self.lang in ("eng", "pcm"):
            return f"{a} {'oh ' if 0 < m < 10 else ''}{b}".strip() if m else f"{a} o'clock" if 0 < h <= 12 else f"{a} hundred"
        if self.lang == "fra":
            return f"{re.sub(r'un$', 'une', a)} heure{'s' if h > 1 else ''} {b}".strip()
        if self.lang in ("deu", "nld"):
            return f"{'ein' if h == 1 and self.lang == 'deu' else a} {'Uhr' if self.lang == 'deu' else 'uur'} {b}".strip()
        if self.lang == "pol" and h:
            return f"{self.polish(h, 'ej' if before in ('o', 'od', 'do', 'po', 'przed') else 'a')} {b}".strip()
        if self.lang in ("spa", "ita", "por"):
            joint = {"spa": "y", "ita": "e", "por": "e"}[self.lang]
            a = {"spa": "una", "ita": "una", "por": "uma"}[self.lang] if h == 1 else "duas" if self.lang == "por" and h == 2 else a
            return f"{a} {joint} {b}" if m else a
        return None                                           # Swahili and Hausa count hours differently

    def ordinal(self, n: str, feminine: bool = False) -> str:
        w = self.whole(int(n), "ordinal")
        return " ".join(re.sub("o$", "a", x) for x in w.split()) if feminine else w

    def decade(self, m) -> str:
        return re.sub("y$", "ie", self.whole(int(m[1]), "year" if len(m[1]) == 4 else "cardinal")) + "s"

    def grouped(self, m) -> str:
        return ", ".join(self.digits(g) for g in re.findall(r"\d+", m[0]))

    def read(self, t: str) -> str:
        def date(m, day, month, year):
            before = m[1].strip().lower()
            said = self.date(int(day), int(month), int(year) if year else None, before)
            return m[1] + said if said else m[0]
        word = r"((?:\b[^\W\d]+\s)?)"                        # the word in front
        t = t.replace("\u2212", "-")
        t = re.sub(word + r"\b(\d{4})-(\d{2})-(\d{2})\b", lambda m: date(m, m[4], m[3], m[2]), t)
        t = re.sub(word + r"\b(\d{1,2})([/.-])(\d{1,2})\3(\d{4})\b",     # day first; month first only when it cannot be a day
                   lambda m: date(m, m[4], m[2], m[5]) if int(m[4]) > 12 else date(m, m[2], m[4], m[5]), t)
        t = re.sub(word + r"\b(0\d|[12]\d|3[01])/(0\d|1[0-2])\b(?!/)", lambda m: date(m, m[2], m[3], None), t)
        t = re.sub(word + r"(?<!:)\b(\d{1,2}):(\d{2})\b(?!:)(?:\s?(?:Uhr|uur|h)\b)?",
                   lambda m: m[1] + (self.time(int(m[2]), int(m[3]), m[1].strip().lower()) or f"{m[2]} {m[3]}"), t)
        # phone numbers and other long groups, digit by digit
        t = re.sub(r"\+\d{1,3}(?:[ -]?\d{2,})+|\b0\d{2,4}(?:[ -]\d{2,4})+\b|(?<![\w-])\d+(?:-\d+){2,}(?![\w-])", self.grouped, t)
        t = re.sub(r"(?<![\w-])(?=[\w-]*\d)(?=[\w-]*[A-Z])[A-Z0-9]+(?:-[A-Z0-9]+)*(?![\w-])", self.code, t)
        if self.lang in _MINUS:
            t = re.sub(r"(?<![^\s(])-\s?(?=[$€£₦]?\d)(?<!\d )", _MINUS[self.lang] + " ", t)
        t = re.sub(r"(?<=\d)\s?[-–]\s?(?=\d)", f" {self.words.get('-', '')} ", t)
        scale = rf"(?:\s({_SCALE[self.lang]})\b)?" if self.lang in _SCALE else "()"
        t = re.sub(rf"([$€£₦])\s?({_NUM}){scale}", lambda m: self.money(m[2], m[1], m[3] or ""), t)
        t = re.sub(rf"({_NUM}){scale}\s?([$€£₦]|zł\b)", lambda m: self.money(m[1], m[3], m[2] or ""), t)
        t = re.sub(rf"(?<![\w.,])({_NUM})\s?({_UNIT})(?![\w/])", lambda m: self.with_unit(m[1], m[2]), t)
        if self.lang in ("eng", "pcm"):
            from num2words import num2words
            t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: num2words(int(m[1]), to="ordinal"), t)
        if self.lang == "eng":
            t = re.sub(r"\b((?:1[1-9]|20)?[2-9]0)s\b", self.decade, t)
        if self.lang == "fra":
            t = re.sub(r"\b1(?:er|re)\b", lambda m: "premier" if m[0].endswith("er") else "première", t)
            t = re.sub(r"\b(\d+)(?:e|ème)\b", lambda m: self.ordinal(m[1]), t)
        if self.lang in ("spa", "por", "ita"):
            t = re.sub(r"\b(\d+)\.?(º|ª)-(?=\d)", rf"\1\2 {self.words['-']} ", t)
            t = re.sub(r"\b(\d+)\.?(º|ª)", lambda m: self.ordinal(m[1], m[2] == "ª"), t)
        dots = "point" if self.lang in ("eng", "pcm") else ""
        t = re.sub(r"(?<![\d.])\d+(?:\.\d+){2,}(?![\d,])",       # version 1.2.3, but not 1.234.567
                   lambda m: m[0] if not dots and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", m[0]) and self.lang not in _COMMA_THOUSANDS else m[0].replace(".", f" {dots} "), t)
        t = re.sub(r"(?<=\d)\s*[/=:]\s*(?=\d)", " ", t)
        t = re.sub(rf"([^\W\d_])?({_NUM})(?=([^\W\d_])?)", lambda m: f"{m[1] + ' ' if m[1] else ''}{self.number(m[2], year=True)}{' ' if m[3] else ''}", t)
        if "&" in self.words:
            t = t.replace(" & ", f" {self.words['&']} ")
        for unit in self.words.values():                      # "Naira ₦1,500", "kashi 25%": the word is already there
            if unit.endswith("{}"):
                w = unit.split()[0]
                t = re.sub(rf"\b({w}) {w}\b", r"\1", t, flags=re.IGNORECASE)
        t = re.sub(r"\bkashi kashi\b", "kashi", t)
        return re.sub(r"[ \u00a0\u202f]+", " ", t).strip()

    def code(self, m) -> str:
        """Codes such as AB-4471-Z: letters and digits one at a time."""
        parts = re.findall(r"[A-Z]+|\d+", m[0])
        if len(parts) == 2:
            a, b = parts
            if a.isdigit() and len(a) < 4 and len(b) == 1 and "-" not in m[0]:
                return f"{self.whole(int(a))} {b}"                            # seat 14C
            if len(a) > 3 and len(b) < 4 and a.isalpha():
                return f"{a} {self.whole(int(b))}"                            # COVID-19
        said = [self.digits(p) if p.isdigit() else " ".join(p) for p in parts]
        return (" " if len(m[0]) < 4 else ", ").join(said)                    # MP3


_READERS: Dict[str, _Reader] = {}


def spoken(text: str, lang: str) -> str:
    """``text`` with its numbers written out in ``lang`` (a three-letter code). Unchanged when there are none, or no rules."""
    if lang not in _WORDS or not re.search(r"\d", text):
        return text
    if lang not in _READERS:
        _READERS[lang] = _Reader(lang)
    return unicodedata.normalize("NFC", _READERS[lang].read(text))
