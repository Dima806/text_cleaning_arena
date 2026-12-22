# Every Text-Cleaning Step You Were Taught Was Built for a Model You No Longer Use

## I ran four cleaning pipelines past a keyword search, a bag-of-words classifier, and a transformer. One stemming step took a search from 0.19 to 0.98 and did nothing at all for the model sitting next to it.

I gave the same five search queries to two retrieval systems and cleaned the text four different ways before either of them saw it. A classic keyword search, BM25, scored 0.19 on raw text and 0.98 once I stemmed every word down to its root. A dense retriever, the kind built on a pretrained encoder, scored 1.0 on raw text and 1.0 after the exact same stemming. Same queries, same documents, same relevance labels. One cleaning step was the difference between a broken search and a working one for the first system, and a complete waste of effort for the second.

That gap is the whole story. Text cleaning is the most ritualized step in applied NLP. Every tutorial opens the same way: lowercase everything, strip the punctuation, drop the stopwords, stem or lemmatize, delete the numbers. Most of us apply that pipeline on reflex, as a mandatory first step, and almost nobody runs the un-cleaned version next to it to check what it cost. So I built a small benchmark to do exactly that, on a two-core machine with no GPU, and measured four cleaning pipelines against three models on classification and retrieval.

![Retrieval nDCG by pipeline, BM25 versus dense](../outputs/figures/nb05_retrieval_ndcg.png)

*Source: author*

Before anything else, two definitions, because the rest leans on them. **A pipeline here is a named bundle of cleaning steps.** I used four of them. `none` is the raw text. `minimal` fixes whitespace and unicode and nothing else. `standard` is the common tutorial recipe: lowercase, remove stopwords, lemmatize. `aggressive` is the kitchen sink: everything in standard plus stemming and number removal. **Every accuracy number below is cross-validated**, which means the data is cut into five parts, the model trains on four and is scored on the fifth, five times over, so a single lucky split cannot flatter the result.

## The ritual, and the model it was written for

The cleaning steps are not arbitrary. They were designed, correctly, for sparse bag-of-words models. If you represent a document as a vector of word counts, your vocabulary is your feature space, and a large vocabulary full of near-duplicates is a problem. Lowercasing merges `Run` and `run`. Stemming merges `run`, `runs`, and `running` into one feature. Stopword removal deletes common words that carry little standalone signal. Each step shrinks the vocabulary, and a smaller vocabulary meant denser features and a model that generalized from less data.

You can watch the shrinkage happen. On my sentiment corpus, removing stopwords cut the vocabulary by about 20 percent, from 81 distinct words to 65. Stemming took off another couple of percent. Lowercasing and punctuation stripping and number removal did almost nothing to the vocabulary on this particular text, because the sentences were already simple, which is itself a useful reminder that these steps buy you very different amounts depending on the data in front of you.

![Vocabulary reduction by cleaning step](../outputs/figures/nb01_vocab_reduction_by_step.png)

*Source: author*

That is the case for cleaning, and it is a real case, for a model that counts words. The trouble is that the models most people reach for now do not count words. A modern sentence encoder was pretrained on raw text, casing and stopwords and punctuation included, and it learned to use all of it. Feeding it text that has been lowercased and stripped of stopwords hands it a degraded copy of exactly the input it was trained to read.

## What the cleaning actually deletes

The clearest way to see the damage is to run one sentence through the pipelines and read the output. Take this line, which is positive:

`The US release of Apple Vision Pro was NOT a flop, I would never doubt them!`

The `standard` pipeline turns it into:

`release apple vision pro flop, would doubt`

Read that back. The word `NOT` is gone, because `not` is on every stopword list. The word `never` is gone for the same reason. `US`, the country, has been deleted entirely, because lowercased it becomes `us`, and `us` is a stopword too. `Apple`, the company, is now `apple`, the fruit. What started as a defense of the product is now the phrase `flop ... doubt`, which reads like a complaint. The cleaning did not just lose information. It inverted the meaning.

The negation case is not a one-off. Across the sentiment corpus, the `standard` and `aggressive` pipelines deleted 33 negations, one in every sentence that had one. The `none` and `minimal` pipelines deleted zero. This is not a bug in my stopword list. It is the standard English stopword list, and `not`, `no`, and `never` are in it by design, because for a word-counting model those words are low-signal noise. For any task where tone or negation carries the label, they are the signal.

![Negations deleted from the sentiment corpus by each pipeline](../outputs/figures/nb02_negations_removed_by_pipeline.png)

*Source: author*

Stemming adds a quieter kind of damage. The `aggressive` version of the same sentence is `releas appl vision pro flop would doubt`. The stemmer has chopped `release` to `releas` and `Apple` to `appl`, neither of which is a real word. A bag-of-words model does not care, since `releas` is just a column. A transformer's tokenizer does care, because it splits those non-words into odd little pieces it never saw during pretraining, and the representation gets worse.

## Why stemming saves BM25 and skips the encoder

Now back to the retrieval result, because it shows the split more cleanly than anything else. I built the retrieval set so the relevant documents use different word forms than the query. A query asks about `running marathons`; the document that answers it talks about a `runner` who `runs` a `marathon`. A distractor document that is not relevant happens to contain the exact phrase `running late`.

**BM25 scores a document by how many of the query's words it contains, weighted by how rare each word is.** On raw text, the query word `running` does not match `runs` or `runner`, and `marathons` does not match `marathon`. The relevant documents share no surface word with the query, so BM25 scores them near zero, and the distractor with the literal word `running` floats to the top. That is why raw BM25 managed only 0.19. Stemming collapses `running`, `runs`, and `runner` to the same root and `marathons` to `marathon`, the query and the documents finally overlap, and BM25 climbs to 0.98. The `standard` pipeline, which lemmatizes plurals but leaves verb endings alone, lands in between at 0.63.

The dense retriever sat at 1.0 through all of this. It encodes the query and the documents into vectors and ranks by similarity, and the encoder already knows that `running` and `runs` and `runner` are the same idea, because it learned that from raw text. It needed no help merging word forms, so the cleaning that rescued BM25 did nothing for it. On a different corpus, mangling the input with a stemmer would start to hurt the encoder, which is the other half of the same lesson: normalization that increases surface overlap is a lever for a lexical retriever and a liability for a dense one.

## Classification, where the loss is quieter

I expected the classification arena to show cleaning helping the bag-of-words model, the way the textbooks promise, while it hurt the transformer. On this data it did neither of those cleanly. It took points off both.

![Sentiment, macro-F1 by pipeline and model](../outputs/figures/nb04_arena_sentiment.png)

*Source: author*

On sentiment, the transformer scored a perfect 1.0 on raw and minimal text, dropped to 0.99 under standard cleaning, and fell to 0.96 under the aggressive pipeline. The bag-of-words model started lower, at 0.99, and also finished at 0.96 under aggressive. The ordering is the same for both: raw at the top, aggressive at the bottom. The topic task tells a sharper version of it. The transformer stayed at 1.0 for three of the four pipelines and only slipped, to 0.92, under the aggressive one, while the bag-of-words model fell from 0.76 on raw text to 0.65 once cleaning kicked in.

![Topic, macro-F1 by pipeline and model](../outputs/figures/nb04_arena_topic.png)

*Source: author*

The honest summary is that the aggressive pipeline, the one most tutorials actually ship, was the worst choice in every cell of the grid, and raw or minimal was the best choice in every cell. Cleaning did the least harm on the topic task, where a document's subject survives being stemmed and de-stopworded, and the most harm on sentiment, where negation and tone are the label and the cleaning deletes them.

## A rule you can follow

Pulling it together, the rule is not "never clean." It is that the right amount of cleaning depends on the model and the task, and the default is tuned for a model many of us no longer use.

![A decision framework for text cleaning](../outputs/figures/nb06_decision_framework.png)

*Source: author*

If you are running a classic bag-of-words or TF-IDF model, standard cleaning is a reasonable starting point. If you are running a transformer or any pretrained model, do the minimum: fix the whitespace and leave the casing, the stopwords, and the punctuation alone. For sparse retrieval with BM25, stemming and normalization help, sometimes enormously. For dense retrieval, feed the raw text the encoder expects. And for any task where a negation or the tone carries the label, do not remove stopwords, because the stopword list will quietly delete the word the label depends on.

The rule that outranks all of those is the one the benchmark exists to make easy. I wrote the comparison as two functions. One, `clean(text, pipeline)`, applies any of the four pipelines so you can read what each does to your own text. The other, `evaluate_cleaning(texts, labels, model)`, runs every pipeline through cross-validation and reports which one wins for your model on your data. The point is to measure the step instead of assuming it, because the step is irreversible. Once you lowercase and strip and stem, the original is gone, the model trains, a respectable number comes back, and you never learn that it would have been two points higher without the cleaning, because you never ran the raw baseline.

## What this does and does not prove

I should be plain about the limits, because they matter. These corpora are small and I wrote them myself, which is what let me know every right answer, but it also means the classification tasks are easy enough that both models already sit near the ceiling. That ceiling is why cleaning here only ever subtracts, and why I did not see the textbook pattern where the same step lifts the bag-of-words model while it drags the transformer down. On longer, noisier, real documents, with a larger vocabulary of genuine surface variants, I would expect cleaning to start earning its keep for the sparse model again. The direction of each effect is the claim, not the exact decimal.

The two effects I am confident in are the two the benchmark pins down regardless of corpus size. Stemming rescues a lexical retriever and does nothing for a dense one, by a mechanism you can trace word by word. And the standard stopword list deletes `not`, `no`, and `never`, every single time, on every sentence that contains them, which is a strange default to apply on reflex to a sentiment model.

The code, the notebooks, and every figure in this piece are in the repository, built to run end to end inside a two-core, eight-gigabyte GitHub Codespace. If you have a text task of your own, the most useful thing you can do with it is the thing the ritual skips: clean the text four ways, score your model on all four, and keep the one that wins.
