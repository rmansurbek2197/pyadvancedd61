class BM25Ranker:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b

    def calculate_bm25(self, tf, dl, avdl, idf):
        numerator = self.k1 + 1
        denominator = self.k1 * ((1 - self.b) + self.b * dl / avdl) + tf
        return idf * tf * numerator / denominator

    def calculate_idf(self, df, N):
        return N / df + 1

    def calculate_tf(self, freq):
        return freq

    def calculate_dl(self, doc_len):
        return doc_len

    def calculate_avdl(self, doc_lens):
        return sum(doc_lens) / len(doc_lens)

class Document:
    def __init__(self, id, text):
        self.id = id
        self.text = text

class Index:
    def __init__(self):
        self.doc_freq = {}
        self.doc_lens = {}

    def add_doc(self, doc):
        self.doc_lens[doc.id] = len(doc.text.split())
        for word in doc.text.split():
            if word not in self.doc_freq:
                self.doc_freq[word] = 1
            else:
                self.doc_freq[word] += 1

    def search(self, query, ranker):
        scores = {}
        for doc_id in self.doc_lens:
            score = 0
            for word in query.split():
                if word in self.doc_freq:
                    idf = ranker.calculate_idf(self.doc_freq[word], len(self.doc_lens))
                    tf = self.calculate_tf(doc_id, word)
                    dl = self.doc_lens[doc_id]
                    avdl = self.calculate_avdl(self.doc_lens.values())
                    score += ranker.calculate_bm25(tf, dl, avdl, idf)
            scores[doc_id] = score
        return scores

    def calculate_tf(self, doc_id, word):
        return self.doc_lens[doc_id].count(word)

    def calculate_avdl(self, doc_lens):
        return sum(doc_lens) / len(doc_lens)

index = Index()
docs = [
    Document(1, "This is a sample document"),
    Document(2, "Another example document"),
    Document(3, "A document with different words")
]
for doc in docs:
    index.add_doc(doc)

ranker = BM25Ranker()
query = "sample document"
scores = index.search(query, ranker)
for doc_id, score in scores.items():
    print(f"Document {doc_id}: {score}")