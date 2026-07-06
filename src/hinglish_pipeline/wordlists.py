"""Curated seed vocabulary for the language-ID classifier.

These are not the whole language -- they are a labeled training/eval set:
common high-frequency romanized Hindi and English tokens, hand-curated
across parts of speech (pronouns, verbs, question words, adjectives,
emotion words, common nouns, connectives). The char n-gram classifier in
lid.py trains on these and generalizes to tokens outside the list; the
lists themselves also serve as the deterministic dictionary fast-path for
common/ambiguous function words.
"""

HINDI_ROMAN_WORDS = [
    # pronouns
    "main", "mujhe", "mera", "meri", "mere", "hum", "humein", "hamara",
    "hamari", "hamare", "tu", "tera", "teri", "tere", "tum", "tumhara",
    "tumhari", "tumhe", "aap", "aapka", "aapki", "aapke", "yeh", "ye",
    "woh", "wo", "unka", "unki", "uska", "uski", "iska", "iski", "khud",
    "apna", "apni", "apne", "inka", "inki",
    # verbs / verb forms
    # note: "the" (Hindi plural past-tense of "hona") is deliberately
    # excluded here even though it's a valid Hindi word -- it collides
    # with the English article "the", and in code-mixed text the
    # English reading dominates. A real cross-lingual homograph; a
    # context-free token classifier can't resolve it without sentence
    # context, which is exactly the kind of switch-point ambiguity the
    # research protocol's annotation rules exist to handle.
    "hai", "hain", "tha", "thi", "hoga", "hogi", "honge", "kar",
    "karo", "karna", "karte", "karti", "karta", "kiya", "ki", "kiye",
    "raha", "rahi", "rahe", "jana", "jaana", "jao", "gaya", "gayi",
    "gaye", "aana", "aaya", "aayi", "aaye", "dena", "diya", "di", "diye",
    "lena", "liya", "li", "liye", "dekhna", "dekha", "dekhi", "bolna",
    "bola", "boli", "sunna", "suna", "khana", "khaya", "peena", "piya",
    "chalna", "chala", "baithna", "baitha", "sona", "soya", "uthna",
    "utha", "samajhna", "samjha", "milna", "mila", "mili", "chahiye",
    "sakta", "sakti", "sakte", "paya", "paayi", "rakha", "rakhi",
    # question words
    "kya", "kyun", "kaise", "kab", "kahan", "kaun", "kitna", "kitne",
    "kitni",
    # negation
    "nahi", "nahin", "na", "mat",
    # adjectives
    "acha", "accha", "achha", "bura", "bahut", "bahot", "bilkul",
    "sundar", "khoobsurat", "ganda", "saaf", "bada", "bara", "chota",
    "lamba", "chhota", "naya", "purana", "sasta", "mehenga", "tez",
    "dheere", "jaldi", "thoda", "zyada", "kam", "poora", "adha",
    # emotion / sentiment words
    "khush", "khushi", "dukh", "dukhi", "gussa", "pareshan", "pasand",
    "napasand", "maza", "mazedaar", "bekaar", "faltu", "lajawab",
    "kamaal", "shandar", "zabardast", "badhiya", "theek", "sahi",
    "galat",
    # nouns
    "ghar", "kaam", "paisa", "samay", "din", "raat", "subah", "shaam",
    "dost", "parivar", "bhai", "behen", "maa", "baap", "beta", "beti",
    "padhai", "naukri", "gaadi", "sadak", "bazaar", "dukaan", "cheez",
    "baat", "kahani", "gaana",
    # conjunctions / particles
    "aur", "ya", "lekin", "kyunki", "isliye", "toh", "bhi", "sab",
    "kuch", "koi", "sabhi", "hi", "jo", "jis", "jise", "jiska",
    # time words
    "aaj", "kal", "parso", "abhi", "phir", "hamesha", "kabhi", "roz",
]

ENGLISH_WORDS = [
    # function words
    "the", "is", "was", "were", "are", "be", "been", "being", "a", "an",
    "and", "or", "but", "not", "no", "yes", "this", "that", "these",
    "those", "it", "he", "she", "they", "we", "you", "i", "my", "your",
    "his", "her", "our", "their",
    # sentiment / emotion adjectives
    "good", "bad", "great", "terrible", "awesome", "awful", "nice",
    "horrible", "love", "hate", "like", "dislike", "happy", "sad",
    "angry", "disappointed", "excited", "bored", "amazing", "fantastic",
    "wonderful", "disgusting", "disappointing", "boring", "interesting",
    "exciting", "best", "worst", "better", "worse",
    # common nouns
    "movie", "food", "service", "restaurant", "place", "time", "day",
    "night", "work", "job", "money", "family", "friend", "house", "car",
    "road", "market", "shop", "book", "song", "story", "school",
    "office", "meeting", "call", "message", "phone", "computer",
    "internet", "water", "tea", "coffee", "breakfast", "lunch",
    "dinner", "morning", "evening",
    # time / adverbs
    "today", "tomorrow", "yesterday", "now", "later", "soon", "always",
    "never", "sometimes", "really", "very", "so", "too", "quite",
    "extremely", "actually", "basically", "honestly", "obviously",
    "definitely", "probably", "maybe", "perhaps",
    # other common adjectives
    "important", "difficult", "easy", "simple", "complicated",
    "expensive", "cheap", "fast", "slow", "big", "small", "long",
    "short", "new", "old", "young", "beautiful", "ugly", "clean",
    "dirty", "hot", "cold", "warm", "cool",
]
