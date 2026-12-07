"""South Estonian tokenization, local morphology, proofing, rule taggers, collocations, corpora/WordNet, and HF Hub loaders."""
from . import corpus
from .adapters import ConlluCommand, FastTextClassifier, LanguageScore, LeakageLinter, SmugriTranslator, StanzaBackend, email_entities
from .clauses import Clause, Phrase, VerbChain, extract_phrases, extract_verb_chains, segment_clauses
from .collocations import Collocation, FrequencyItem, extract_collocations, extract_frequencies, iter_sqlite_corpus
from .compounds import BUILTIN_COMPOUND_LEXICON, CompoundSplit, split_compound_text, split_compounds
from .conllu import ConlluRow, ConlluSentence, format_conllu, parse_conllu, read_conllu
from .extractors import (
    AddressExpression, NumericExpression, TemporalExpression,
    extract_addresses, extract_dates_and_times, extract_numbers, extract_rule_entities,
)
from .giella import Analysis, CG3Reading, CG3Token, Giella, ResourceUnavailable, rule_hyphenate, rule_syllabify
from .hub import (
    CORE_RESOURCES,
    DEFAULT_DATA_REPO,
    DEFAULT_MODEL_REPO,
    DEFAULT_RESEARCH_DATA_REPO,
    ResourceSpec,
    download,
    hf_token,
    list_resources,
    resolve_resource,
)
from .keywords import (
    Keyword,
    extract_keywords,
    extract_keywords_rake,
    extract_keywords_textrank,
    extract_keywords_tfidf,
)
from .lexicon import LexiconClient, LexiconError, LocalLexicon
from .metrics import (
    LexicalDiversityReport,
    ReadabilityReport,
    hapax_ratio,
    lexical_diversity,
    lix,
    lix_level,
    mtld,
    readability,
    root_ttr,
    ttr,
)
from .ner import DEFAULT_GAZETTEER, GazetteerEntry, GazetteerNER, extract_named_entities
from .nlp import (
    ConcordanceLine,
    FreqDist,
    chrf,
    concordance,
    ngrams,
    normalize_dialect_transcription,
    normalize_orthography,
)
from .pipeline import Annotation, Document, Entity, Pipeline, Sentence, redact
from .pos_tagger import AveragedPerceptron, POSTagger, POSToken, tag_pos
from .proofing import ProofingClient, SpellResult, Speller
from .sentiment import (
    EMOTIONS,
    SentimentAnalyzer,
    SentimentEntry,
    SentimentLexicon,
    SentimentMatch,
    SentimentScore,
    analyze_sentiment,
)
from .similarity import (
    FuzzyMatch,
    dialect_fuzzy_key,
    dialect_similarity,
    edit_distance,
    fuzzy_match,
    jaccard_similarity,
    normalized_edit_similarity,
)
from .splits import DEFAULT_DEV_RATIO, DEFAULT_TEST_RATIO, SOURCE_SPLIT_OVERRIDES, SPLIT_SALT, assign_doc_split, split_bucket
from .stemmer import SouthEstonianStemmer, lemmatize, stem
from .text import VARIETIES, Span, Token, paragraphs, split_sentences, tokenize, variety
from .viz import render_document_html, render_spans_html

__version__ = "0.2.0"
__all__ = [
    "AddressExpression", "Analysis", "Annotation", "AveragedPerceptron", "BUILTIN_COMPOUND_LEXICON", "CG3Reading", "CG3Token",
    "Clause", "Collocation", "CompoundSplit", "ConcordanceLine", "ConlluCommand", "ConlluRow",
    "ConlluSentence", "CORE_RESOURCES", "DEFAULT_DATA_REPO", "DEFAULT_DEV_RATIO", "DEFAULT_GAZETTEER",
    "DEFAULT_MODEL_REPO", "DEFAULT_RESEARCH_DATA_REPO", "DEFAULT_TEST_RATIO", "Document", "EMOTIONS",
    "Entity", "FastTextClassifier", "FreqDist", "FrequencyItem", "FuzzyMatch", "GazetteerEntry",
    "GazetteerNER", "Giella", "Keyword", "LanguageScore", "LeakageLinter", "LexicalDiversityReport",
    "LexiconClient", "LexiconError", "LocalLexicon", "NumericExpression", "POSTagger", "POSToken", "Phrase", "Pipeline",
    "ProofingClient", "ReadabilityReport", "ResourceSpec", "ResourceUnavailable", "SOURCE_SPLIT_OVERRIDES",
    "SPLIT_SALT", "Sentence", "SentimentAnalyzer", "SentimentEntry", "SentimentLexicon", "SentimentMatch",
    "SentimentScore", "SmugriTranslator", "SouthEstonianStemmer", "Span", "SpellResult", "Speller",
    "StanzaBackend", "TemporalExpression", "Token", "VARIETIES", "VerbChain", "analyze_sentiment",
    "assign_doc_split", "chrf", "concordance", "corpus", "dialect_fuzzy_key", "dialect_similarity",
    "download", "edit_distance", "email_entities", "extract_addresses", "extract_collocations",
    "extract_dates_and_times", "extract_frequencies", "extract_keywords", "extract_keywords_rake",
    "extract_keywords_textrank", "extract_keywords_tfidf", "extract_named_entities", "extract_numbers",
    "extract_phrases", "extract_rule_entities", "extract_verb_chains", "format_conllu", "fuzzy_match",
    "hapax_ratio", "hf_token", "iter_sqlite_corpus", "jaccard_similarity", "lemmatize", "lexical_diversity",
    "list_resources", "lix", "lix_level", "mtld", "ngrams", "normalize_dialect_transcription",
    "normalize_orthography", "normalized_edit_similarity", "paragraphs", "parse_conllu", "read_conllu",
    "readability", "redact", "render_document_html", "render_spans_html", "resolve_resource", "root_ttr",
    "rule_hyphenate", "rule_syllabify", "segment_clauses", "split_bucket", "split_compound_text",
    "split_compounds", "split_sentences", "stem", "tag_pos", "tokenize", "ttr", "variety",
]
