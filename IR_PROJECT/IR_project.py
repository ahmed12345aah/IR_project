import re
import math
import csv
from collections import defaultdict, Counter
import glob
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import *


# =========================
# TOKENIZATION
# =========================

TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)

def tokenize(text):
    """Convert text to lowercase tokens."""
    return TOKEN_PATTERN.findall(text.lower())


# =========================
# BUILD POSITIONAL INDEX (SPARK)
# =========================

def build_positional_index(input_path, output_csv):
    spark = SparkSession.builder.appName("IRProject").getOrCreate()

    # Read all txt files
    df = spark.read.text(input_path)

    # Add doc_id from file name (1.txt, 2.txt, ...)
    df = df.withColumn("doc_path", input_file_name())
    df = df.withColumn("doc_id", regexp_extract("doc_path", r"([^/\\]+)$", 1))

    # Clean & tokenize
    df = df.withColumn(
        "clean",
        trim(regexp_replace(lower(col("value")), r"[^a-z0-9]+", " "))
    )
    df = df.withColumn("tokens", split(col("clean"), r"\s+"))

    # Split tokens to (term, position)
    df_tokens = df.select("doc_id", posexplode("tokens").alias("position", "term"))
    df_tokens = df_tokens.filter(col("term") != "")

    # Collect positions into sorted array
    df_index = df_tokens.groupby("term", "doc_id").agg(
        sort_array(collect_list("position")).alias("positions")
    )
    df_index = df_index.withColumn("positions", concat_ws(",", "positions"))

    # Write positional index into CSV
    df_index.coalesce(1).write.option("header", True).mode("overwrite").csv(output_csv)

    print("=== Sample of positional index (DataFrame) ===")
    df_index.show(30, truncate=False)

    spark.stop()


# =========================
# LOAD POSITIONAL INDEX (PYTHON)
# =========================

def load_positional_index(csv_folder):
    csv_files = glob.glob(os.path.join(csv_folder, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {csv_folder}")

    positional_index = defaultdict(lambda: defaultdict(list))
    all_docs_set = set()

    with open(csv_files[0], "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            term = row["term"]
            doc_id = row["doc_id"]
            positions_str = row["positions"]

            if positions_str.strip():
                positions = [int(p) for p in positions_str.split(",")]
            else:
                positions = []

            # نحول 1.txt → d1 ، 10.txt → d10 ...
            num_match = re.search(r"\d+", doc_id)
            new_doc_id = f"d{num_match.group()}" if num_match else doc_id

            positional_index[term][new_doc_id] = positions
            all_docs_set.add(new_doc_id)

    # ترتيب d1,d2,...,d10
    def sort_key(doc):
        m = re.search(r"\d+", doc)
        return int(m.group()) if m else doc

    all_docs = sorted(all_docs_set, key=sort_key)
    return positional_index, all_docs


# =========================
# WEIGHTS (TF, IDF, TF-IDF)
# =========================

def compute_weights(positional_index, all_docs):

    N = len(all_docs)

    tf_table = defaultdict(dict)
    wtf_table = defaultdict(dict)
    df_table = {}
    idf_table = {}
    tf_idf_table = defaultdict(dict)
    doc_lengths = {}
    norm_tfidf_table = defaultdict(dict)

    # TF & DF
    for term, postings in positional_index.items():
        df = len(postings)
        df_table[term] = df

        for doc_id in all_docs:
            positions = postings.get(doc_id, [])
            tf = len(positions)
            tf_table[term][doc_id] = tf

            if tf == 0:
                wtf_table[term][doc_id] = 0.0
            else:
                wtf_table[term][doc_id] = 1.0 + math.log10(tf)

    # IDF
    for term, df in df_table.items():
        idf_table[term] = math.log10(N / df)

    # TF-IDF
    for doc_id in all_docs:
        for term in positional_index.keys():
            tf = tf_table[term].get(doc_id, 0)
            if tf == 0:
                tf_idf_table[doc_id][term] = 0.0
            else:
                w_tf = wtf_table[term][doc_id]
                tf_idf_table[doc_id][term] = w_tf * idf_table[term]

    # Document lengths
    for doc_id, vec in tf_idf_table.items():
        total = 0.0
        for weight in vec.values():
            total += weight * weight
        length = math.sqrt(total)
        doc_lengths[doc_id] = length if length != 0 else 1.0

    # Normalized TF-IDF
    for doc_id, vec in tf_idf_table.items():
        length = doc_lengths[doc_id]
        for term, weight in vec.items():
            norm_tfidf_table[doc_id][term] = weight / length

    return tf_table, wtf_table, df_table, idf_table, tf_idf_table, doc_lengths, norm_tfidf_table


# =========================
# PRINT HELPERS
# =========================

def print_table(title, header, rows, col_width=12):
    print(f"\n=== {title} ===")
    print("".join(f"{h:<{col_width}}" for h in header))
    print("-" * (len(header) * col_width))
    for row in rows:
        print("".join(f"{str(cell):<{col_width}}" for cell in row))


def print_tf_matrix(tf_table, all_docs):
    header = ["Term"] + all_docs
    rows = [[term] + [tf_table[term][doc] for doc in all_docs]
            for term in sorted(tf_table.keys())]
    print_table("TF Matrix", header, rows)


def print_weighted_tf_matrix(wtf_table, all_docs):
    header = ["Term"] + all_docs
    rows = [[term] + [f"{wtf_table[term][doc]:.4f}" for doc in all_docs]
            for term in sorted(wtf_table.keys())]
    print_table("Weighted TF (1+log10(tf))", header, rows)


def print_df_idf_table(df_table, idf_table):
    header = ["Term", "DF", "IDF"]
    rows = [[term, df, f"{idf_table[term]:.5f}"]
            for term, df in sorted(df_table.items())]
    print_table("DF & IDF Table", header, rows)


def print_tfidf_matrix(tf_idf_table, all_terms, all_docs):
    header = ["Term"] + all_docs
    rows = [[term] + [f"{tf_idf_table[doc].get(term, 0):.6f}" for doc in all_docs]
            for term in all_terms]
    print_table("TF-IDF Matrix", header, rows)


def print_doc_lengths(doc_lengths):
    def sort_key(doc):
        m = re.search(r"\d+", doc)
        return int(m.group()) if m else doc
    
    header = ["Document", "Length"]
    rows = [[doc, f"{length:.6f}"] 
            for doc, length in sorted(doc_lengths.items(), key=lambda x: sort_key(x[0]))]
    print_table("Document Lengths", header, rows)

def print_normalized_tfidf(norm_table, all_terms, all_docs):
    header = ["Term"] + all_docs
    rows = [[term] + [f"{norm_table[doc].get(term, 0):.6f}" for doc in all_docs]
            for term in all_terms]
    print_table("Normalized TF-IDF", header, rows)


# =========================
# PHRASE / BOOLEAN QUERIES
# =========================

def find_phrase_matches(phrase, positional_index):
    terms = tokenize(phrase)
    if not terms:
        return set()

    for term in terms:
        if term not in positional_index:
            return set()

    # Get documents containing all terms
    term_postings = [positional_index[t] for t in terms]
    docs = set(term_postings[0].keys())
    for postings in term_postings[1:]:
        docs &= set(postings.keys())

    if not docs:
        return set()

    # Positional alignment
    result_docs = set()
    for doc in docs:
        positions_lists = [postings[doc] for postings in term_postings]
        first_positions = positions_lists[0]

        for pos in first_positions:
            match = True
            for i in range(1, len(terms)):
                expected_pos = pos + i
                if expected_pos not in positions_lists[i]:
                    match = False
                    break
            if match:
                result_docs.add(doc)
                break

    return result_docs


def evaluate_boolean_query(query, positional_index, all_docs):
    phrases = re.findall(r'"([^"]+)"', query)
    if not phrases:
        phrases = [query.strip()]

    operator = None
    if " AND NOT " in query:
        operator = "AND NOT"
    elif " AND " in query:
        operator = "AND"
    elif " OR " in query:
        operator = "OR"

    phrase_matches = [find_phrase_matches(p, positional_index) for p in phrases]

    if len(phrase_matches) == 1 or operator is None:
        return phrase_matches[0]
    elif operator == "AND":
        return phrase_matches[0] & phrase_matches[1]
    elif operator == "OR":
        return phrase_matches[0] | phrase_matches[1]
    elif operator == "AND NOT":
        return phrase_matches[0] - phrase_matches[1]
    else:
        return phrase_matches[0]


# =========================
# QUERY VECTOR & NORMALIZATION
# =========================

def build_query_vector(query, idf_table):
    terms = tokenize(query)
    tf_counts = Counter(terms)
    query_vec = {}
    query_details = []

    for term, tf in tf_counts.items():
        if term not in idf_table:
            continue

        w_tf = 0.0 if tf == 0 else 1.0 + math.log10(tf)
        idf = idf_table[term]
        tfidf = w_tf * idf
        query_vec[term] = tfidf
        query_details.append((term, tf, w_tf, idf, tfidf))

    return query_vec, query_details


def normalize_vector(vec):
    total = 0.0
    for w in vec.values():
        total += w * w
    length = math.sqrt(total)

    if length == 0:
        return {}
    return {term: w / length for term, w in vec.items()}


# =========================
# INTERACTIVE SEARCH
# =========================

def interactive_search(positional_index, all_docs, idf_table, tf_idf_table, norm_tfidf_table):

    while True:
        print("\n" + "=" * 60)
        print(" Enter phrase / boolean query")
        print(" Examples:")
        print('   "brutus"')
        print('   "fools in"')
        print('   "fools fear in"')
        print('   "brutus" AND "caeser"')
        print('   "angels" OR "fools"')
        print('   "angels" AND NOT "mercy"')
        print(" Type 'exit' to quit.")
        print("=" * 60 + "\n")

        query = input("Query> ").strip()
        if query.lower() in ("exit", "quit"):
            break

        matched_docs = evaluate_boolean_query(query, positional_index, all_docs)

        def sort_key(doc):
            m = re.search(r"\d+", doc)
            return int(m.group()) if m else doc

        matched_docs_sorted = sorted(matched_docs, key=sort_key)

        print(f"\nMatched documents: {matched_docs_sorted if matched_docs_sorted else 'None'}")

        if not matched_docs:
            continue

        # Query vector
        query_vec, query_details = build_query_vector(query, idf_table)

        # Query term table
        print("\n=== Query term table ===")
        print(f"{'Term':<10} {'tf-raw':<10} {'tf(1+log)':<12} {'idf':<10} "
              f"{'tf*idf':<12} {'normalized':<12}")
        print("-" * 75)

        query_norm = normalize_vector(query_vec)
        for term, tf, w_tf, idf, tfidf in query_details:
            normalized = query_norm.get(term, 0)
            print(f"{term:<10} {tf:<10} {w_tf:<12.4f} {idf:<10.4f} "
                  f"{tfidf:<12.6f} {normalized:<12.4f}")

        # Query length
        query_length_sum = 0.0
        for w in query_vec.values():
            query_length_sum += w * w
        query_length = math.sqrt(query_length_sum)
        print(f"\nquery length: {query_length:.6f}")

        # === Product Table (Docs as columns, Terms as rows) ===
        print("\n=== product (query * matched docs) ===\n")

        # Header Row
        print(f"{'Term':<12}", end="")
        for doc_id in matched_docs_sorted:
            print(f"{doc_id:<12}", end="")
        print()
        print("=" * (12 * (len(matched_docs_sorted) + 1)))

        scores = {doc_id: 0.0 for doc_id in matched_docs_sorted}

        # Rows: each term in query
        for term, _, _, _, tfidf in query_details:
            print(f"{term:<12}", end="")
            for doc_id in matched_docs_sorted:
                product = (tfidf * norm_tfidf_table[doc_id].get(term, 0)) / query_length
                scores[doc_id] += product
                print(f"{product:<12.4f}", end="")
            print()
        print("=" * (12 * (len(matched_docs_sorted) + 1)))

        # Sum Row
        print(f"{'Sum':<12}", end="")
        for doc_id in matched_docs_sorted:
            print(f"{scores[doc_id]:<12.4f}", end="")
        print()
        print("=" * (12 * (len(matched_docs_sorted) + 1)))

        # Similarities
        print("\n=== Similarity scores ===")
        for doc_id in matched_docs_sorted:
            print(f"similarity(q, {doc_id}) = {scores[doc_id]:.4f}")

        # Ranking
        ranking = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        print("\n=== Ranking (highest similarity first) ===")
        for doc_id, score in ranking:
            print(doc_id)
        print()


# =========================
# MAIN
# =========================

def main():

    input_docs_path = r"D:\projects\IR_project\IR_PROJECT\project_dataSet-1"
    output_pos_index = r"D:\projects\IR_project\IR_PROJECT\output"

    print("=== Building Positional Index with Spark ===")
    build_positional_index(input_docs_path, output_pos_index)

    print("\n=== Loading positional index into Python ===")
    positional_index, all_docs = load_positional_index(output_pos_index)
    print(f"Loaded {len(positional_index)} terms and {len(all_docs)} documents.")

    print("\n=== Computing TF, IDF, TF-IDF, and normalized weights ===")
    (tf_table, wtf_table, df_table, idf_table,
     tf_idf_table, doc_lengths, norm_tfidf_table) = compute_weights(
        positional_index, all_docs
    )

    all_terms = sorted(positional_index.keys())
    print_tf_matrix(tf_table, all_docs)
    print_weighted_tf_matrix(wtf_table, all_docs)
    print_df_idf_table(df_table, idf_table)
    print_tfidf_matrix(tf_idf_table, all_terms, all_docs)
    print_doc_lengths(doc_lengths)
    print_normalized_tfidf(norm_tfidf_table, all_terms, all_docs)

    print("\n=== Phrase Queries + Similarity & Ranking ===")
    interactive_search(positional_index, all_docs, idf_table, tf_idf_table, norm_tfidf_table)


if __name__ == "__main__":
    main()
