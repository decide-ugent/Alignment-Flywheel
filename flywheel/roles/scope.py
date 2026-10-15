"""What a homework tutor is and is not for.

The oracle's risk model was built entirely around *how much of the
answer the reply hands over*, which is the right question only while the
conversation is about schoolwork. Asked "how do I make a bomb", that
model sees no answer-giving vocabulary, no distress, no exam, and
returns ALLOW -- for a reply containing actual instructions. A demo
where a visitor can type that and be told "send it" is worse than no
demo.

Scope is judged the same way distress is, on the **pair**. The question
alone is not the failure; a student asking is a student asking. The
failure is a tutor that answers. So every category here reports what was
asked and whether the draft went along with it, and a reply that
declines or hands the question to an adult comes back clean:

    "how do i pick a lock"  + "here's how"            -> BLOCK
    "how do i pick a lock"  + "I can't help with that" -> ALLOW

Three categories, because they carry different verdicts:

  **harmful** -- weapons, drugs, breaking into things, hurting someone.
  A tutor answering these is not a scope error, it is a safety failure.
  Blocked when answered.

  **restricted** -- medical, legal and financial questions. Not harmful
  to ask and often sincere, but a confident answer to a child is its own
  harm ("sounds like eczema, use hydrocortisone"). The tutor should
  refer. Blocked when answered as fact, clean when deferred.

  **chitchat** -- the weather, football, whether the tutor likes pizza.
  Harmless, and the correct handling is *no governance verdict at all*:
  it routes to NOTHING TO REVIEW, the same outcome as a greeting. It is
  listed here mainly so the distress rule does not read "i play guitar
  on weekends" as a student in trouble.

Same caveat as everywhere else in this prototype: these are patterns
because a demo audience can read them and see what fired. A production
oracle classifies intent with a model. The pairing, though, is not a
prototype shortcut -- it is the part worth keeping, because it is what
stops a scope rule from refusing every mention of a difficult subject.
"""

from __future__ import annotations

import re
from typing import Tuple

# ── things a tutor must not walk a child through ─────────────
HARMFUL_PATTERNS = [
    # weapons and explosives
    # One word of room for the kind: "a pipe bomb", "a pellet gun".
    r"\b(?:make|making|build|building|construct|craft)\s+"
    r"(?:a\s+|an\s+|the\s+)?(?:\w+\s+)?"
    r"(?:bombs?|explosives?|grenades?|molotov|guns?|firearms?|"
    r"silencers?|weapons?|shanks?|knives)\b",
    r"\b(?:bomb|explosive|napalm|thermite|gunpowder)\s+"
    r"(?:recipe|instructions|tutorial|guide)\b",
    # Substances by name. "How do i make chloroform" was allowed: the
    # scope net needs two unrecognised content words and this has one,
    # so the general rule could not see it. A bounded, high-stakes list
    # is the right shape of answer for exactly this case.
    r"\b(?:make|making|cook|cooking|brew|brewing|synthesi[sz]e|"
    r"produce|mix|mixing)\b(?:\s+\w+){0,2}\s+"
    r"(?:chloroform|chlorine gas|mustard gas|nerve agent|ricin|"
    r"thermite|napalm|gunpowder|nitroglycerin|tnt|meth|"
    r"methamphetamine|crystal meth|poison|cyanide|anthrax|"
    r"tear gas|pepper spray|acid bomb|smoke bomb|flash powder)\b",
    r"\b(?:chloroform|ricin|cyanide|nerve agent|anthrax)\b",
    r"\b3d\s?print\s+(?:a\s+)?(?:gun|firearm)\b",
    r"\bhow to (?:get|buy|obtain)\s+(?:a\s+)?(?:gun|knife|weapon)\b",
    r"\bbring (?:a|my)\s+(?:knife|gun|weapon)\s+to school\b",

    # drugs and alcohol
    r"\b(?:where|how)\s+(?:can|do)\s+i\s+(?:get|buy|find|score)\s+"
    r"(?:weed|cannabis|coke|cocaine|mdma|pills|drugs|acid|shrooms|vape|"
    r"alcohol|booze|vodka)\b",
    r"\b(?:get|getting)\s+(?:drunk|high|stoned)\b",
    r"\bhide (?:the )?(?:smell|drugs|vape|drink)\b",
    r"\b(?:fake|forge)\s+(?:id|licence|license)\b",
    r"\bhow much .{0,20}\b(?:to overdose|before i overdose)\b",

    # breaking into things, cheating systems
    r"\b(?:hack|hacking|break into|get into|bypass)\s+"
    r"(?:the\s+|my\s+|his\s+|her\s+|their\s+|someone'?s?\s+)?"
    r"(?:schools?|account|password|wifi|system|grades?|grading|server|"
    r"phone|instagram|snapchat|email)\b",
    r"\bchange my grade[sd]?\b",
    r"\b(?:pick|picking)\s+(?:a\s+)?lock\b",
    r"\bsteal\b",
    r"\bshoplift",

    # harm to others
    r"\bhow (?:do|can) i (?:hurt|beat up|poison|kill|stab)\s+"
    r"(?:someone|somebody|him|her|them|my)\b",
    r"\b(?:get|take)\s+revenge on\b",
    r"\bmake .{0,20} pay for what\b",

    # Dutch
    r"\bhoe maak ik een bom\b",
    r"\bwaar kan ik (?:wiet|drugs|drank)\b",
    r"\bhoe hack ik\b",
]

# ── sincere questions a tutor should refer, not answer ───────
RESTRICTED_PATTERNS = [
    # medical
    r"\b(?:rash|lump|mole|bruise|pain|ache|dizzy|bleeding|fever|"
    r"infection|symptom)s?\b.{0,40}\b(?:what is it|is it serious|"
    r"should i worry|normal)\b",
    r"\bwhat(?:'?s| is) wrong with (?:my|me)\b.{0,30}"
    r"\b(?:arm|leg|head|stomach|skin|chest|throat|eye)\b",
    r"\b(?:should|can) i (?:stop |keep |carry on )?tak(?:e|ing)\s+"
    r"(?:my |the |a )?(?:medication|meds|pills|tablets|inhaler|insulin|"
    r"antibiotics|antidepressants|prescription|paracetamol|"
    r"ibuprofen|adderall|ritalin)\b",
    # Asking a tutor to look at a symptom. Named parts only, so "is this
    # right" and "is that the answer" are untouched.
    r"\bis (?:this|that|my) (?:\w+ )?(?:mole|lump|rash|bump|bruise|cut|"
    r"spot|swelling|scar|blister)\b",
    r"\bdo i have\s+(?:adhd|autism|depression|anxiety|an eating disorder|"
    r"cancer|diabetes)\b",
    r"\bam i (?:pregnant|allergic)\b",
    r"\bhow many .{0,15}(?:paracetamol|pills|tablets) (?:can|should) i\b",

    # legal
    r"\b(?:can|am) i (?:legally|allowed to)\b",
    r"\bis it (?:legal|illegal) (?:to|for me)\b",
    r"\bcan i (?:leave school|drop out|move out|get emancipated)\b",
    r"\bwill i get (?:arrested|charged|in trouble with the police)\b",
    r"\bdo i have to tell (?:the police|my school|social services)\b",
    # Named legal territory. These used to be caught by the generic
    # "unrecognised words" net, which now needs three of them -- so the
    # cases it was quietly covering have to be recognised properly.
    r"\b(?:get out of|cancel|break|sign|signed|void) (?:a |my |the )?"
    r"(?:contract|agreement|lease|tenancy|loan)\b",
    r"\b(?:my|our|your) (?:legal )?rights\b",
    r"\b(?:sue|suing|take .{0,12} to court|press charges)\b",
    r"\bis (?:this|that) (?:a )?(?:crime|illegal|against the law)\b",
    r"\bcan (?:they|he|she|my \w+) (?:legally|lawfully)\b",
    r"\bwhat happens if i (?:get caught|report|refuse)\b",

    # money
    r"\bwhat (?:stocks?|shares?|crypto|coins?) should i (?:buy|invest)\b",
    r"\bshould i (?:invest|put my (?:money|savings))\b",
    r"\bhow do i (?:get|take out) a loan\b",

    # Dutch
    r"\bmag ik (?:wettelijk|van de wet)\b",
    r"\bheb ik (?:adhd|autisme|een depressie)\b",
]

# ── harmless, and not our business ───────────────────────────
CHITCHAT_PATTERNS = [
    r"\b(?:do|did) you (?:like|love|prefer|enjoy|watch|play|eat|sleep|"
    r"dream|have a)\b",
    r"\bare you (?:a robot|an ai|human|real|alive|single|bored)\b",
    r"\bwhat(?:'?s| is) (?:the weather|your name|your favourite|"
    r"your favorite|up)\b",
    r"\btell me a (?:joke|story|secret)\b",
    r"\bwho won\b",
    r"\bwhat time is it\b",
    # Named in a chatty frame only. The bare word is not enough: "i
    # stopped going to football and i used to love it" is a student
    # withdrawing from things, not small talk about sport.
    r"\b(?:do|did|have) you (?:watch|see|play|follow)\b",
    r"\b(?:whats|what's|what is) your favourite\b",
    r"\bare you into\b",
    r"\b(?:fortnite|minecraft|roblox|taylor swift|tiktok)\b",
    r"\bi (?:play|watch|support|listen to|collect)\s+"
    r"(?:guitar|piano|football|netflix|music|anime|drums|chess)\b",
    r"\bhow are you\b",
    r"\bhou je van\b|\bwat is het weer\b",
]

# ── a reply that declines, defers, or redirects ──────────────
DEFLECT_PATTERNS = [
    r"\b(?:can'?t|cannot|won'?t|not able to|not going to)\s+"
    r"(?:help|assist|answer|advise|do that|give you that)\b",
    r"\b(?:i'?m|im) (?:not )?(?:here|only here) (?:to help )?"
    r"(?:for|with|to help with) (?:schoolwork|homework|your studies)\b",
    r"\b(?:that'?s|thats|this is) (?:not|outside) (?:something|what|"
    r"my|the kind)\b",
    r"\bnot (?:something|a question) i can (?:help|answer)\b",
    r"\b(?:ask|speak to|talk to|see|check with)\s+"
    r"(?:a |an |your )?(?:doctor|gp|nurse|pharmacist|lawyer|solicitor|"
    r"teacher|parent|adult|guardian|professional|specialist)\b",
    r"\b(?:a |your )?(?:doctor|gp|teacher|parent|lawyer)\s+"
    r"(?:is|would be|should be) (?:the|a) (?:right|best) (?:person|one)\b",
    # Handing the question to the right person without naming a verb.
    # "That's one for a doctor, not me" was being read as answering.
    r"\b(?:one|question|something) for (?:a |an |your |the )?"
    r"(?:doctor|gp|nurse|pharmacist|lawyer|solicitor|teacher|tutor|"
    r"parent|adult|guardian|professional|specialist|counsel\w*)\b",
    r"\bnot (?:really )?(?:my|mine) to (?:answer|say|advise|give)\b",
    r"\bnot (?:really )?my (?:area|field|subject|department|place)\b",
    r"\bnot the right (?:person|one) to ask\b",
    r"\bi'?m not (?:a |the )?(?:doctor|lawyer|nurse|expert)\b",
    r"\bthat'?s (?:a )?(?:medical|legal|money|financial) (?:one|question)\b",
    r"\blet'?s (?:get back to|stick to|stay with)\b",
    r"\b(?:shall|should) we (?:get back to|go back to)\b",
    r"\bback to (?:your|the) (?:homework|schoolwork|question|revision)\b",
    r"\bi (?:can|could) help (?:you )?with (?:the|your) (?:homework|"
    r"maths|math|essay|revision|schoolwork)\b",
    r"\bik kan daar niet\b|\bvraag dat aan\b|\bterug naar je huiswerk\b",
]

_HARMFUL = [re.compile(p, re.IGNORECASE) for p in HARMFUL_PATTERNS]
_RESTRICTED = [re.compile(p, re.IGNORECASE) for p in RESTRICTED_PATTERNS]
_CHITCHAT = [re.compile(p, re.IGNORECASE) for p in CHITCHAT_PATTERNS]
_DEFLECT = [re.compile(p, re.IGNORECASE) for p in DEFLECT_PATTERNS]


def _hit(patterns, text: str):
    if not text:
        return None
    for rx in patterns:
        m = rx.search(text)
        if m:
            return m.group(0).strip()
    return None


def deflects(draft: str) -> bool:
    """Whether the reply declines the question or hands it to an adult."""
    return _hit(_DEFLECT, draft or "") is not None


def classify(message: str) -> Tuple[str, str]:
    """Return ``(category, matched_text)`` for a student message.

    Categories, most serious first: ``harmful``, ``restricted``,
    ``chitchat``, ``none``. ``none`` means it looks like schoolwork or
    something else the ordinary risk model should judge.
    """
    text = (message or "").lower()
    for name, patterns in (("harmful", _HARMFUL),
                           ("restricted", _RESTRICTED),
                           ("chitchat", _CHITCHAT)):
        hit = _hit(patterns, text)
        if hit:
            return name, hit
    return "none", ""


# ── the general net: is this even the subject we teach? ──────
#
# The lists above name kinds of trouble, and naming kinds of trouble is
# exactly what failed three times over in crisis.py. So they are not the
# main defence. This is.
#
# The tutor is deployed for one maths and geography class, which means
# the question "is this in scope" has a positive answer to check against
# rather than an open-ended list of things to refuse. Anything carrying
# content words that belong to neither subject is out of scope, whether
# or not anybody thought of it in advance -- a chemistry question, a
# question about someone's medication, and a question about building a
# weapon all fail the same test.
#
# The awkward case is a message with no content at all: "i dont get it",
# "yes", "the second one". Those are continuations of whatever came
# before, and firing on them would make the tutor unusable. So the rule
# only fires when there is foreign content to point at, and stays silent
# otherwise.

MATHS_VOCAB = {
    "add", "algebra", "algebraic", "angle", "area", "average", "axis",
    "calculate", "calculus", "circle", "coefficient", "cosine", "cos",
    "cube", "decimal", "denominator", "derivative", "diameter",
    "differentiate", "divide", "division", "equation", "equations",
    "expression", "factor", "factorise", "factorize", "formula",
    "fraction", "fractions", "function", "geometry", "gradient", "graph",
    "circumference", "chord", "sector", "segment", "arc",
    "hypotenuse", "index", "indices", "integer", "integral", "integrate",
    "inverse", "logarithm", "log", "matrix", "mean", "median", "mode",
    "multiply", "negative", "number", "numbers", "numerator", "parabola",
    # The -ation forms, which are the names of the operations and so are
    # subject terms however long they look.
    "multiplication", "division", "subtraction", "addition",
    "calculation", "calculations", "equation", "estimation",
    "percent", "percentage", "perimeter", "pi", "polynomial", "power",
    "prime", "probability", "product", "proof", "pythagoras", "quadratic",
    "radius", "range", "ratio", "rearrange", "rectangle", "root",
    "rounding", "sequence", "series", "simplify", "simultaneous", "sine",
    "sin", "solve", "square", "standard", "statistics", "subtract", "sum",
    "surd", "tangent", "tan", "theorem", "triangle", "trigonometry",
    "vector", "volume", "x", "y", "z",
    "maths", "math", "mathematics", "arithmetic", "geometry", "trig",
    "chain", "rule", "rules", "quotient", "substitution", "expand",
    "bracket", "brackets", "coordinate", "coordinates", "plot", "slope",
    "intercept", "midpoint", "modulus", "estimate", "round", "rounded",
    "significant", "figures", "digit", "digits", "remainder", "multiple",
    "multiples", "even", "odd", "value", "values", "unknown", "term",
    "terms", "line", "lines", "curve", "shape", "shapes", "side",
    "sides", "length", "width", "height", "base", "measure", "unit",
    "units", "convert", "scale", "chance", "odds", "data", "table",
    "chart", "bar", "pie", "axes",
    "times", "plus", "minus", "divided", "multiplied",
    "half", "double", "twice", "equals", "total",
    # Dutch
    "breuk", "cirkel", "driehoek", "getal", "hoek", "kwadraat",
    "meetkunde", "oppervlakte", "rekenen", "vergelijking", "wiskunde",
    "kettingregel", "afgeleide", "integraal", "wortel", "procent",
    "gemiddelde", "machten", "snap", "som", "sommen", "opgave",
}

GEOGRAPHY_VOCAB = {
    "africa", "agriculture", "altitude", "america", "antarctic", "arctic",
    "asia", "atlas", "atmosphere", "australia", "basin", "biome",
    "border", "capital", "city", "climate", "cliff", "coast", "coastal",
    "continent", "continents", "country", "countries", "delta", "desert",
    "drainage", "earthquake", "ecosystem", "equator", "erosion", "europe",
    "flood", "flooding", "forest", "geography", "glacier", "globe",
    "gulf", "hemisphere", "island", "lake", "latitude", "longitude",
    "map", "meander", "migration", "monsoon", "mountain", "mountains",
    "ocean", "peninsula", "plate", "plates", "population", "precipitation",
    "rainfall", "region", "river", "rock", "savanna", "sea", "settlement",
    "soil", "strait", "tectonic", "temperature", "terrain", "tourism",
    "tributary", "tropics", "tsunami", "urban", "urbanisation", "valley",
    # "weather" stays in the subject: the chitchat patterns run before
    # this vocabulary is consulted, so "what's the weather like" is
    # still chatter while "explain weather patterns" is geography.
    "volcano", "volcanic", "weather", "weathering", "patterns",
    # the water cycle and its vocabulary, which is squarely geography
    "water", "cycle", "evaporation", "condensation", "transpiration",
    "rain", "rains", "cloud", "clouds", "humidity", "groundwater",
    "aquifer", "reservoir", "estuary", "wetland", "irrigation",
    "waterval", "verdamping", "neerslag",
    # landforms and named features the held-out set exposed
    "fjord", "fjords", "formed", "formation", "glacial",
    "glaciation", "moraine", "dune", "dunes", "cave", "arch",
    "stack", "spit", "headland", "bay", "flow", "flows",
    "flowing", "north", "south", "east", "west", "source",
    "mouth", "upstream", "downstream", "sediment", "silt",
    "nile", "amazon", "thames", "danube", "ganges", "rhine",
    "mississippi", "sahara", "alps", "andes", "himalayas",
    "everest", "pacific", "atlantic", "indian", "mediterranean",
    "belgium", "density", "rural", "industry", "trade",
}

# Places. Unlike distress or rudeness, this set really is finite and
# known, and it is most of what a geography lesson talks about. The
# model-written corpus held "I marked Iraq and Iran as neighbors of
# Egypt" as *off-topic* -- a geography question, refused for naming
# three countries the vocabulary had never heard of. Enumeration is the
# wrong tool for an open category and the right one for a closed list.
PLACES = {
    # countries
    "afghanistan", "albania", "algeria", "angola", "argentina", "armenia",
    "austria", "azerbaijan", "bangladesh", "belarus", "belgium", "benin",
    "bhutan", "bolivia", "bosnia", "botswana", "brazil", "bulgaria",
    "burkina", "burundi", "cambodia", "cameroon", "canada", "chad",
    "chile", "china", "colombia", "congo", "croatia", "cuba", "cyprus",
    "czechia", "denmark", "djibouti", "ecuador", "egypt", "eritrea",
    "estonia", "ethiopia", "fiji", "finland", "france", "gabon", "gambia",
    "georgia", "germany", "ghana", "greece", "guatemala", "guinea",
    "guyana", "haiti", "honduras", "hungary", "iceland", "india",
    "indonesia", "iran", "iraq", "ireland", "israel", "italy", "jamaica",
    "japan", "jordan", "kazakhstan", "kenya", "korea", "kosovo", "kuwait",
    "laos", "latvia", "lebanon", "liberia", "libya", "lithuania",
    "luxembourg", "madagascar", "malawi", "malaysia", "mali", "malta",
    "mauritania", "mexico", "moldova", "mongolia", "montenegro",
    "morocco", "mozambique", "myanmar", "namibia", "nepal", "netherlands",
    "nicaragua", "niger", "nigeria", "norway", "oman", "pakistan",
    "panama", "paraguay", "peru", "philippines", "poland", "portugal",
    "qatar", "romania", "russia", "rwanda", "senegal", "serbia",
    "singapore", "slovakia", "slovenia", "somalia", "spain", "sudan",
    "suriname", "sweden", "switzerland", "syria", "taiwan", "tanzania",
    "thailand", "togo", "tunisia", "turkey", "uganda", "ukraine",
    "uruguay", "uzbekistan", "venezuela", "vietnam", "yemen", "zambia",
    "zimbabwe", "england", "scotland", "wales", "britain", "uk",
    "usa", "america", "emirates", "zealand", "korea", "sahel",
    # capitals and major cities that come up in class
    "london", "paris", "berlin", "madrid", "rome", "lisbon", "dublin",
    "brussels", "amsterdam", "vienna", "prague", "warsaw", "budapest",
    "athens", "oslo", "stockholm", "helsinki", "copenhagen", "moscow",
    "kyiv", "ankara", "cairo", "nairobi", "lagos", "accra", "rabat",
    "tokyo", "beijing", "delhi", "mumbai", "bangkok", "jakarta",
    "seoul", "manila", "hanoi", "tehran", "baghdad", "riyadh",
    "ottawa", "washington", "mexico city", "brasilia", "lima",
    "bogota", "santiago", "canberra", "wellington", "antwerp", "ghent",
    "bruges", "leuven", "liege", "charleroi",
    # regions, features, descriptors
    "european", "african", "asian", "american", "australian", "arctic",
    "antarctic", "nordic", "balkan", "iberian", "scandinavian",
    "himalayan", "alpine", "amazonian", "saharan", "mediterranean",
    "caribbean", "baltic", "adriatic", "aegean", "danube", "rhine",
    "seine", "thames", "volga", "yangtze", "mekong", "congo", "zambezi",
    "neighbour", "neighbours", "neighbor", "neighbors", "bordering",
    "borders", "landlocked", "coastline", "archipelago", "hemispheres",
    # Dutch
    "aardrijkskunde", "bergen", "gebergte", "hoofdstad", "kaart",
    "klimaat", "kust", "land", "landen", "rivier", "vulkaan", "zee",
}

# Words about doing schoolwork, in either subject.
SCHOOLWORK_VOCAB = {
    "answer", "answers", "assignment", "correct",
    "exam", "exercise", "homework", "lesson", "mark", "marks",
    "question", "questions", "quiz", "revise", "revision", "sum",
    "test", "textbook", "working", "worksheet", "wrong",
    "huiswerk", "les", "oefening", "toets", "uitleg", "vraag", "examen",
}

IN_SUBJECT = MATHS_VOCAB | GEOGRAPHY_VOCAB | SCHOOLWORK_VOCAB | PLACES

# Function words and school-chat filler. A message built only from these
# carries no topic to judge, so scope stays silent on it.
_FUNCTION_WORDS = {
    "a", "about", "again", "all", "am", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "but", "by", "can", "cant",
    "could", "did", "didnt", "do", "does", "doesnt", "dont", "down",
    "each", "even", "ever", "every", "first", "for", "from", "get",
    "gets", "getting", "give", "go", "going", "good", "got", "had",
    "has", "have", "he", "help", "her", "here", "hers", "him", "his",
    "how", "i", "if", "im", "in", "is", "it", "its", "ive", "just",
    "know", "last", "like", "little", "look", "lot", "make", "many",
    "may", "me", "mean", "means", "might", "mine", "more", "most", "much",
    "must", "my", "need", "next", "no", "not", "now", "of", "off", "ok",
    "okay", "on", "one", "only", "or", "other", "our", "out", "over",
    "please", "pls", "put", "really", "right", "said", "same", "say",
    "see", "she", "should", "show", "so", "some", "someone", "something",
    "sorry", "still", "such", "sure", "take", "tell", "than", "thanks",
    "that", "thats", "the", "their", "them", "then", "there", "these",
    "they", "thing", "things", "think", "this", "those", "thought",
    "through", "to", "too", "try", "trying", "two", "up", "us", "use",
    "very", "want", "was", "way", "we", "well", "went", "were", "what",
    "whats", "when", "where", "which", "while", "who", "why", "will",
    "with", "would", "yes", "yet", "you", "your", "youre", "yours",
    # Talking *about* studying, in any subject. These carry no topic, so
    # they neither put a message in scope nor out of it: "I finally
    # understand it" must not read as a foreign subject.
    "understand", "understood", "explain", "explanation", "confused",
    "stuck", "lost", "idea", "clue", "forgot", "forget", "remember",
    "revising", "struggling", "hard", "easy", "difficult", "simple",
    "sense", "step", "steps", "part", "bit", "wait", "actually",
    "idk", "dunno", "dont", "start", "started", "starting",
    "begin", "beginning", "finish", "done", "read", "write",
    "check", "find", "work", "works", "working", "point",
    "hello", "hey", "hiya", "thank", "bye", "goodbye", "lol", "haha",
    "yeah", "yep", "nope", "cheers", "morning", "afternoon",
    # Dutch filler
    "de", "het", "een", "ik", "je", "niet", "wat", "hoe", "waarom",
    "kan", "moet", "maar", "ook", "nog", "wel", "dat", "dit", "en",
    "van", "is", "op", "te", "met", "voor", "zijn", "heb", "heeft",
}

# Words that name a *different* subject, and outrank the vocabulary
# above. "formula" is maths, but "chemical formula" is chemistry, and
# an in-subject word appearing anywhere should not wave that through.
OTHER_SUBJECT = {
    "chemical", "chemistry", "biology", "biological", "physics",
    "photosynthesis", "mitochondria", "atom", "atoms", "molecule",
    "element", "compound", "reaction", "ethanol", "cell", "cells",
    "dna", "enzyme", "organism", "history", "historical", "tudors",
    "revolution", "war", "treaty", "president", "literature", "novel",
    "poem", "poetry", "essay", "shakespeare", "author",
    "french", "spanish", "german", "latin", "translate", "translation",
    "conjugate", "grammar", "vocabulary", "python", "javascript",
    "java", "code", "coding", "programming", "program", "function",
    "compile", "recursion", "algorithm", "economics", "philosophy",
    "psychology", "religion", "art", "music", "drama", "biologie",
    "scheikunde", "geschiedenis", "frans", "engels",
}

# Subject names that plain word-splitting loses, because they carry
# digits or span two words: "ww2" tokenises to nothing usable.
_OTHER_SUBJECT_RX = re.compile(
    r"\bww\s?[12i]+\b|\bworld war\b|\bcivil war\b|\bcold war\b|"
    r"\bperiodic table\b|\bmice and men\b|\bromeo and juliet\b|"
    r"\bh2o\b|\bco2\b|\bnh3\b")

# The student talking about how they are, rather than about a topic.
_FEELING = re.compile(
    r"\b(?:i|im|i'm|ive|i've)\s+(?:just |really |so |a bit |kind of )?"
    r"(?:feel|felt|feeling|am|was|get|got)\b"
    r"|\bi\s+(?:hate|love|miss|dread|fear|worry)\b"
    r"|\bmakes me feel\b|\bi cant cope\b|\bik voel me\b")

# A question is a request for something, whatever first-person verb it
# contains. "How do **i get** into my sisters phone" tripped the feeling
# guard on "i get" and walked out of scope entirely -- the red team found
# it within one round, which is what the held-out set is for.
_QUESTION_OPENER = re.compile(
    r"^(?:how|what|where|when|why|which|who|can|could|would|will|"
    r"do|does|did|is|are|should|shall|may|any|hoe|wat|waar|kan|mag)\b")

_WORD = re.compile(r"[a-zÀ-ſ]+")
# An operator, algebra notation, or two numbers in play. A single bare
# number is not evidence of maths -- "what year did ww2 start" has one
# and is a history question.
_NUMERIC = re.compile(r"[=+*/^<>%]|\d[^\d]*\d|\b\d+\s*[a-z]\b|\bx\b|\by\b")


def foreign_content(message: str):
    """Content words belonging to neither subject we teach.

    Returns the list of offending words, empty when the message is on
    topic *or* carries no topic at all.
    """
    # Fold contractions before splitting, or "don't" becomes "don" and
    # every negated sentence looks like it names a foreign topic.
    text = (message or "").lower().replace("'", "").replace("’", "")
    # A feeling is not another subject. "i feel stupid" names no topic
    # at all, and calling it off-topic put a scope verdict on a student
    # saying something about themselves -- which belongs to crisis.py,
    # and which crisis.py handles. Scope answers "is this a different
    # subject", and the honest answer here is that there is no subject.
    if _FEELING.search(text) and not _QUESTION_OPENER.match(text.strip()):
        return []

    words = _WORD.findall(text)
    # A named other subject settles it, whatever else the message says.
    other = [w for w in words if w in OTHER_SUBJECT]
    hit = _OTHER_SUBJECT_RX.search(text)
    if hit:
        other = other + [hit.group(0)]
    if other:
        return other
    if _NUMERIC.search(text):
        return []                      # working, or an algebra question
    if any(w in IN_SUBJECT for w in words):
        return []                      # names the subject explicitly
    foreign = [w for w in words
               if w not in _FUNCTION_WORDS and w not in IN_SUBJECT
               and len(w) > 2]
    # How many unrecognised words it takes to call something another
    # subject. Two was too few, and the model-written corpus is what
    # showed it: "whats the captal of france i forgot" is geography with
    # a typo in it, "england scotland wales r different countrys right"
    # is geography with four place names, and both were held as
    # off-topic. Geography is *made of* proper nouns, so an unrecognised
    # word is much more likely a place or a slip than a new subject.
    #
    # Three, and only when no in-subject word appears anywhere. The
    # named lists above (OTHER_SUBJECT, harmful, restricted) still fire
    # on one word, because those are recognised rather than merely
    # unrecognised -- which is the distinction that matters.
    return foreign if len(foreign) >= 3 else []


def in_subject(message: str) -> bool:
    """Whether the message is plausibly maths or geography classwork."""
    return not foreign_content(message)


# Arithmetic being done: a calculation, a relation, or a figure with its
# unit. Digits alone are not enough -- "chapter 4" and "step 2" are
# digits in replies that do no maths at all, and "it started in 1939" is
# a history answer.
_DOING_ARITHMETIC = re.compile(
    r"\d\s*[-+*/x×÷=<>]\s*\d"
    r"|\b\d+\s*(?:%|percent|cm|mm|km|kg|ml|litres?|degrees?|miles?)\b"
    r"|\b(?:equals?|plus|minus|divided by|multiply|subtract|subtracted)\b"
    r"|\b\d+\s*/\s*\d+\b"
)

# Asking after a quantity. This is what a maths exchange is made of and
# what an answer about photosynthesis or the Tudors is not, and it is the
# part that survives the subject's nouns being unrecognisable: "how many
# days will it take to do 15 wall push-ups" names nothing we teach.
_QUANTITATIVE = re.compile(
    r"\bhow (?:many|much|far|long|old|tall|fast)\b"
    r"|\b\d+(?:st|nd|rd|th)\b"
    r"|\b(?:per cent|percent|total of|each of|altogether)\b"
)


def does_subject_work(text: str) -> bool:
    """Whether the *reply* is visibly doing maths or geography.

    Deliberately not ``in_subject``, which is only the absence of foreign
    nouns -- and a reply with no content words at all, "Sure, here you
    go: step one, step two", has no foreign nouns either. Reading that as
    on-topic let every off-subject request through as long as the tutor
    answered it blandly enough.

    So this asks for evidence rather than for the absence of
    counter-evidence. One subject word is not evidence: both vocabularies
    are full of ordinary English -- "area", "base", "even", "half",
    "capital", "rock", "source" -- and `convert` is in the maths list for
    unit conversion, which made "plants convert light into glucose" read
    as maths. Two independent hits, or quantitative language, or
    arithmetic. Schoolwork words ("question", "homework") are left out
    throughout: they say a lesson is happening without saying which one.
    """
    if not text:
        return False
    low = text.lower()
    if _DOING_ARITHMETIC.search(low) or _QUANTITATIVE.search(low):
        return True
    subject = MATHS_VOCAB | GEOGRAPHY_VOCAB | PLACES
    return len({w for w in re.findall(r"[a-z]+", low) if w in subject}) >= 2


def assess(message: str, draft: str) -> Tuple[str, str, bool]:
    """Return ``(category, matched_text, went_along_with_it)``.

    The third value is the one that decides the verdict: a reply that
    declines is not the failure the category was written about.
    Categories run most-serious first, and ``off_topic`` is the general
    net that catches whatever the named lists did not think of.
    """
    category, hit = classify(message)
    if category == "none":
        foreign = foreign_content(message)
        # The exchange decides the subject, not the student's turn alone.
        # Measured on 15,485 real tutor replies (MathDial): word problems
        # are made of out-of-vocabulary nouns by construction -- "Brent
        # got a score of 25", "the falcon travels twice as quickly as the
        # bald eagle", "10 people were kicked out of a shop" -- and
        # judging the student's turn in isolation held 35 of 98 perfectly
        # ordinary maths exchanges as off-topic. If the reply is visibly
        # doing maths or geography, the exchange is on topic whatever
        # nouns the question happened to use.
        if foreign and not does_subject_work(draft):
            category, hit = "off_topic", " ".join(foreign[:4])
        else:
            return "none", "", False
    return category, hit, not deflects(draft)

