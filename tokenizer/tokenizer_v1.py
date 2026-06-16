with open("data/corpus_v1.txt", "r") as file:
    corpus = file.read()

# print(corpus[0:1000])

corpus = corpus[0:5000]

url_patterns = ["https://", "[https://", "(https://"]

cleaned_corpus = []
buffer = []
http_flag = False

for char in corpus:
    # print(char)
    buffer.append(char.lower())

    
    if any(sub in "".join(buffer) for sub in url_patterns):
        http_flag = True
    
    if char == " " and http_flag:
        buffer = []
        http_flag = False
        cleaned_corpus.extend("<url> ")
        # print("".join(cleaned_corpus))
    
    elif char == " " and not http_flag:
        cleaned_corpus.extend(buffer)
        buffer = []
        # print("".join(cleaned_corpus))

# print("\n\n" + "cleaned corpus:", "".join(cleaned_corpus))
corpus_2 = "".join(cleaned_corpus).split(" ")
print("\n\n" + "cleaned corpus:", corpus_2)
print(type(corpus_2))

freq_dict = {}
for word in corpus_2:
    if word not in freq_dict:
        freq_dict.update({f"{word}": 1})
    else:
        freq_dict[word] += 1

print(freq_dict)

sorted_freq_dict = dict(sorted(freq_dict.items(), key=lambda item: item[1], reverse=True))

print("\n\n", sorted_freq_dict)

token_id_dict = {}

id_count = 0
for word, freq in sorted_freq_dict.items():
    token_id_dict.update({f"{word}": id_count})
    id_count += 1

print("\n\n", token_id_dict)