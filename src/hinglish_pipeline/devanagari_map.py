"""Hand-verified Roman -> Devanagari spellings for the curated Hindi
vocabulary in wordlists.py.

Why a lookup table and not a pure rule-based transliterator: informal
romanized Hindi is phonetically ambiguous about vowel length ("acha" vs.
"achha" vs. the actual spelling "अच्छा") in a way that a deterministic
ITRANS-style mapper (see transliteration.py's fallback) cannot resolve --
it drops or mis-lengthens the final vowel. A trained transliteration
model (e.g. AI4Bharat's IndicXlit) learns the correct mapping from data
and would replace this table; it depends on `fairseq`, which needs a C++
build toolchain not available in this environment (see README roadmap).
This table is the correctly-spelled ground truth for the demo's core
vocabulary; anything outside it goes through the ITRANS fallback and may
be imperfect for the reason above.
"""

DEVANAGARI_MAP = {
    # pronouns
    "main": "मैं", "mujhe": "मुझे", "mera": "मेरा", "meri": "मेरी",
    "mere": "मेरे", "hum": "हम", "humein": "हमें", "hamara": "हमारा",
    "hamari": "हमारी", "hamare": "हमारे", "tu": "तू", "tera": "तेरा",
    "teri": "तेरी", "tere": "तेरे", "tum": "तुम", "tumhara": "तुम्हारा",
    "tumhari": "तुम्हारी", "tumhe": "तुम्हें", "aap": "आप",
    "aapka": "आपका", "aapki": "आपकी", "aapke": "आपके", "yeh": "यह",
    "ye": "ये", "woh": "वह", "wo": "वो", "unka": "उनका", "unki": "उनकी",
    "uska": "उसका", "uski": "उसकी", "iska": "इसका", "iski": "इसकी",
    "khud": "खुद", "apna": "अपना", "apni": "अपनी", "apne": "अपने",
    "inka": "इनका", "inki": "इनकी",
    # verbs / verb forms
    "hai": "है", "hain": "हैं", "tha": "था", "thi": "थी", "the": "थे",
    "hoga": "होगा", "hogi": "होगी", "honge": "होंगे", "kar": "कर",
    "karo": "करो", "karna": "करना", "karte": "करते", "karti": "करती",
    "karta": "करता", "kiya": "किया", "ki": "की", "kiye": "किए",
    "raha": "रहा", "rahi": "रही", "rahe": "रहे", "jana": "जाना",
    "jaana": "जाना", "jao": "जाओ", "gaya": "गया", "gayi": "गई",
    "gaye": "गए", "aana": "आना", "aaya": "आया", "aayi": "आई",
    "aaye": "आए", "dena": "देना", "diya": "दिया", "di": "दी",
    "diye": "दिए", "lena": "लेना", "liya": "लिया", "li": "ली",
    "liye": "लिए", "dekhna": "देखना", "dekha": "देखा", "dekhi": "देखी",
    "bolna": "बोलना", "bola": "बोला", "boli": "बोली", "sunna": "सुनना",
    "suna": "सुना", "khana": "खाना", "khaya": "खाया", "peena": "पीना",
    "piya": "पिया", "chalna": "चलना", "chala": "चला", "baithna": "बैठना",
    "baitha": "बैठा", "sona": "सोना", "soya": "सोया", "uthna": "उठना",
    "utha": "उठा", "samajhna": "समझना", "samjha": "समझा", "milna": "मिलना",
    "mila": "मिला", "mili": "मिली", "chahiye": "चाहिए", "sakta": "सकता",
    "sakti": "सकती", "sakte": "सकते", "paya": "पाया", "paayi": "पाई",
    "rakha": "रखा", "rakhi": "रखी",
    # question words
    "kya": "क्या", "kyun": "क्यों", "kaise": "कैसे", "kab": "कब",
    "kahan": "कहाँ", "kaun": "कौन", "kitna": "कितना", "kitne": "कितने",
    "kitni": "कितनी",
    # negation
    "nahi": "नहीं", "nahin": "नहीं", "na": "ना", "mat": "मत",
    # adjectives
    "acha": "अच्छा", "accha": "अच्छा", "achha": "अच्छा", "bura": "बुरा",
    "bahut": "बहुत", "bahot": "बहुत", "bilkul": "बिल्कुल",
    "sundar": "सुंदर", "khoobsurat": "खूबसूरत", "ganda": "गंदा",
    "saaf": "साफ", "bada": "बड़ा", "bara": "बड़ा", "chota": "छोटा",
    "lamba": "लंबा", "chhota": "छोटा", "naya": "नया", "purana": "पुराना",
    "sasta": "सस्ता", "mehenga": "महंगा", "tez": "तेज़", "dheere": "धीरे",
    "jaldi": "जल्दी", "thoda": "थोड़ा", "zyada": "ज़्यादा", "kam": "कम",
    "poora": "पूरा", "adha": "आधा",
    # emotion / sentiment words
    "khush": "खुश", "khushi": "खुशी", "dukh": "दुख", "dukhi": "दुखी",
    "gussa": "गुस्सा", "pareshan": "परेशान", "pasand": "पसंद",
    "napasand": "नापसंद", "maza": "मज़ा", "mazedaar": "मज़ेदार",
    "bekaar": "बेकार", "faltu": "फालतू", "lajawab": "लाजवाब",
    "kamaal": "कमाल", "shandar": "शानदार", "zabardast": "ज़बरदस्त",
    "badhiya": "बढ़िया", "theek": "ठीक", "sahi": "सही", "galat": "गलत",
    # nouns
    "ghar": "घर", "kaam": "काम", "paisa": "पैसा", "samay": "समय",
    "din": "दिन", "raat": "रात", "subah": "सुबह", "shaam": "शाम",
    "dost": "दोस्त", "parivar": "परिवार", "bhai": "भाई", "behen": "बहन",
    "maa": "माँ", "baap": "बाप", "beta": "बेटा", "beti": "बेटी",
    "padhai": "पढ़ाई", "naukri": "नौकरी", "gaadi": "गाड़ी",
    "sadak": "सड़क", "bazaar": "बाज़ार", "dukaan": "दुकान",
    "cheez": "चीज़", "baat": "बात", "kahani": "कहानी", "gaana": "गाना",
    # conjunctions / particles
    "aur": "और", "ya": "या", "lekin": "लेकिन", "kyunki": "क्योंकि",
    "isliye": "इसलिए", "toh": "तो", "bhi": "भी", "sab": "सब",
    "kuch": "कुछ", "koi": "कोई", "sabhi": "सभी", "hi": "ही", "jo": "जो",
    "jis": "जिस", "jise": "जिसे", "jiska": "जिसका",
    # time words
    "aaj": "आज", "kal": "कल", "parso": "परसों", "abhi": "अभी",
    "phir": "फिर", "hamesha": "हमेशा", "kabhi": "कभी", "roz": "रोज़",
}
