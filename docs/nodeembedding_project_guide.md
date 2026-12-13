# Node Embeddings on DBLP: A Beginner's Guide to the Whole Project

- **Author:** Miraj Ahsan Ullah
- **Last updated:** December 2026
- **Report:** [`report/nodeembedding_project_report.pdf`](report/nodeembedding_project_report.pdf)

This guide explains the project in plain language. You don't need a machine-learning background to follow it. Every technical word is explained the first time it appears, usually with an everyday comparison.

**How to read it**

- **Parts 1–5** tell the story: what we did and what we found. Read these first.
- **Parts 6–9** are practical: how to run the code, why we made each choice, what went wrong, and the honest limits.
- **The appendices** hold every exact number, a word list, and the references. Look things up there when you need them.

---

## Contents

- [Part 1. The whole project in plain words](#part-1-the-whole-project-in-plain-words)
- [Part 2. The ideas you need](#part-2-the-ideas-you-need)
- [Part 3. The data, step by step](#part-3-the-data-step-by-step)
- [Part 4. What each script does](#part-4-what-each-script-does)
- [Part 5. What we found](#part-5-what-we-found)
- [Part 6. How to run everything](#part-6-how-to-run-everything)
- [Part 7. The choices we made and why](#part-7-the-choices-we-made-and-why)
- [Part 8. Problems we ran into](#part-8-problems-we-ran-into)
- [Part 9. Honest limitations](#part-9-honest-limitations)
- [Appendix A. All the numbers](#appendix-a-all-the-numbers)
- [Appendix B. Word list](#appendix-b-word-list)
- [Appendix C. References](#appendix-c-references)

---

## Part 1. The whole project in plain words

### The data

Imagine a huge list of computer scientists, and a second list of **who has written a paper with whom**. That's a **network**:
- every person is a dot
- every "wrote a paper together" is a line between two dots

Ours has about 317,000 people and about 1 million lines. It comes from DBLP, a public database of computer-science papers.

There's also a third piece of information: **which conferences and journals each person published in**. This is our **answer key**.

### The question

> If you only knew who wrote papers with whom, could you work out which research group (conference or journal) each person belongs to?

A school comparison: someone gives you only a list of who hangs out with whom, and asks you to sort the students into groups. Afterwards you compare your groups with the real club membership lists. If they match well, friendships reveal club membership. If they don't, they don't. Either answer is interesting.

This isn't a trick question with an obvious answer. Where you **publish** and who you **write with** are different things. You can write with people from other fields, and publish in several places.

### How we answer it

1. **Give every person a "position" made of 128 numbers.** Think of it as an address in an imaginary space. People who work closely together should end up with nearby addresses. This is called a **node embedding**. We make these positions in two ways, called **DeepWalk** and **Node2Vec**.
2. **Check whether people from the same conference ended up near each other.** We sort the positions into groups and compare those groups with the answer key.
3. **Improve and stress-test it.** We tune the settings, repeat runs to see how much results change, and compare with an older method.
4. **Find out who gets placed wrongly, and why.**
5. **Grade it a second way,** the way the original DeepWalk and Node2Vec papers do.

The positions are made **only from the "who wrote with whom" lines**. The method never sees the answer key. The answer key is used for grading, and to choose which people to study (we kept the 15 biggest groups).

### What we found, in one minute

1. **It partly works.** The positions capture a good deal of group membership, more than an older, non-learning method (spectral clustering), even when that method is set up properly.
2. **"Explorer" settings work better.** Node2Vec works best when its imaginary walker is told to wander far from where it started rather than circle nearby.
3. **Popular people aren't the hard cases.** People with many co-authors are *not* harder to place. People whose co-authors mostly belong to *other* groups are.
4. **Many mistakes come from the sorting step, not the positions.** The sorting method we used (k-Means) gave some venues several bins and left four venues with none. Two pairs of groups are also genuinely mixed together in the network.
5. **The positions know more than the sorting shows.** A different test, which learns from some people's groups and predicts the rest, gets 73.6% right. The sorting got 52.9%.
6. **A surprise.** Simply guessing each person's group from their co-authors' groups gets 84.5% right, *if* you already know most people's groups. When you only know a few (10%), the learned positions win clearly.

---

## Part 2. The ideas you need

Each idea below has three parts: **what it is**, **an everyday comparison**, and **why this project needs it**.

### 2.1 Networks

- **What it is.** A set of **nodes** (dots, here people) and **edges** (lines, here "wrote a paper together").
  - A person's **degree** is how many lines touch them, i.e. how many different co-authors they have.
  - A **connected piece** (the formal name is *connected component*) is a group of dots you can travel between by following lines.
  - If the network breaks into several pieces, the biggest one is the **main piece** (formally the *giant component*, or *largest connected component*).
- **Comparison.** A map of islands and bridges. Each island group you can walk around without a boat is one connected piece.
- **Why we need it.** Our network breaks into 227 pieces, and that affected several steps.

### 2.2 The answer key ("ground-truth communities")

- **What it is.** A **community** is a group of people who are more connected to each other than to outsiders. The dataset comes with a ready-made list of communities, called **ground-truth communities** ("ground truth" just means "the real answer"). The dataset's creators built them from conferences and journals, which they call **venues**, in three steps:
  1. Take one venue and every person who published there.
  2. If those people form several separate connected pieces in the network, **each piece counts as its own community**.
  3. Throw away any piece with fewer than 3 people.
- **Three things follow from this:**
  - **One venue can become several communities.** The files don't name venues and the people are just numbers, so we can't tell whether two of our communities came from the same venue.
  - **Every community is connected by design.** So the answer key already has a little bit of network structure built in.
  - **Communities overlap.** Someone who published in two venues belongs to two communities.
- **Comparison.** Club membership lists, where one student can be in several clubs.
- **Why we need it.** It's what lets us *grade* our results instead of just looking at pictures.

> **Shortcut used in this guide:** "venue" means "venue-based ground-truth community".

### 2.3 Why give each person 128 numbers? (node embedding)

- **What it is.** Most data-analysis tools need every item to be a list of numbers. A network only gives you connections. A **node embedding** gives every person a list of numbers, here 128, so that people who are close in the network get similar numbers.
- **Comparison.** A map. Two cities close on a map have similar coordinates, 2 numbers each. We use 128 numbers instead of 2, so there's room to capture more complicated relationships.
- **Why we need it.** Once everyone has coordinates, we can sort them into groups, train a predictor on them, or draw them.

### 2.4 The trick borrowed from language (Word2Vec)

- **What it is.** **Word2Vec** is a well-known method that gives every *word* a list of numbers. Its idea: *you can tell what a word means from the words around it*. "Coffee" and "tea" appear near similar words ("cup", "hot", "drink"), so they get similar numbers.
  - The version we use is called **skip-gram**. It plays a guessing game: given one word, guess which words appear near it in real sentences.
  - Guessing among every word in the language each time is slow. **Negative sampling** is a shortcut: the model is shown a real nearby word plus a few random fake ones, and only has to tell them apart.
- **Comparison.** Learning a new word by noticing which words it keeps company with.
- **Why we need it.** DeepWalk and Node2Vec reuse exactly this machinery. Just replace "words" with "people".

### 2.5 DeepWalk: turning the network into "sentences"

- **What it is.** DeepWalk makes the network look like text:
  1. Put an imaginary **walker** on a person. It hops to a random co-author, then a random co-author of *that* person, and so on. The list of people it visits is a **random walk**, for example `person 17 → person 402 → person 9 → …`.
  2. Treat each walk as a sentence and each person as a word.
  3. Give all the walks to Word2Vec.

  People who often appear close together in walks, because they're close in the network, get similar numbers.
- **Comparison.** Following a chain of introductions at a conference. The people you meet in the same few steps are probably from the same circle.
- **Our settings:**

| Setting | Our value | Plain meaning |
|---|---|---|
| walks per person | 10 | each person is a starting point 10 times (141,880 walks in total) |
| walk length | 80 | each walk visits 80 people |
| window | 10 | people up to 10 steps apart in a walk count as "near each other" |
| numbers per person | 128 | the length of each person's coordinate list |
| training passes | 5 | how many times the model reads all the walks |

### 2.6 Node2Vec: a walker with preferences

- **What it is.** Node2Vec is DeepWalk with a smarter walker. After stepping from person A to person B, the walker picks its next step with a bias controlled by two dials:
  - **p ("return" dial).** How keen the walker is to step straight *back* to A. A higher p means it rarely goes back.
  - **q ("explore" dial).** How keen it is to move *away* from A, versus staying among A's other co-authors:
    - **q smaller than 1:** the walker is an **explorer**. It prefers to move further out, reaching other parts of the group. Textbooks call this **DFS-like**, short for "depth-first search".
    - **q bigger than 1:** the walker is a **homebody**. It prefers to stay around its starting area. Textbooks call this **BFS-like**, "breadth-first search".
  - **p = 1 and q = 1:** no preference at all. That's exactly DeepWalk.
- **Comparison.** Two tourists in a new city. One keeps walking to new neighbourhoods (small q). The other circles the blocks around the hotel (large q).
- **Why we need it.** Changing q changes *what kind of closeness* the numbers capture. The Node2Vec authors showed that explorer walks capture "which group are you in" (people in the same group end up close), while homebody walks capture "what role do you play" (for example, people who act as bridges end up close even if they're far apart).

> **Memory aid:** small q = explorer = DFS-like. Big q = homebody = BFS-like. It's easy to mix these up.

Our main Node2Vec run uses p = 1, q = 0.5. Tuning later found q = 0.25 slightly better.

### 2.7 t-SNE: drawing 128 dimensions on flat paper

- **What it is.** We can't draw 128 dimensions. **t-SNE** squashes everyone's 128 numbers down to 2, so we can make a scatter plot. It tries to keep people who were neighbours still next to each other.
- **Comparison.** Flattening a globe onto a paper map. Nearby places stay nearby, but distances between continents and the sizes of countries get distorted.
- **Why we need it.** For pictures only. **Never measure anything from a t-SNE plot**: the gaps between clusters and the sizes of clusters mean nothing. We drew 5,000 randomly chosen people, since t-SNE is slow, and used the same people and settings for both methods so the pictures are comparable.

### 2.8 k-Means: sorting people into 15 bins

- **What it is.** **k-Means** splits points into a chosen number of groups, here 15, one per venue. **Clustering** is the general word for this kind of automatic grouping.
  1. Drop 15 "centre" markers.
  2. Assign every person to the nearest marker.
  3. Move each marker to the middle of its people.
  4. Repeat steps 2–3 until nothing changes.
- **Comparison.** Placing 15 bus stops so that everyone walks as little as possible to their nearest stop.
- **Its weakness, which matters a lot later:** it prefers groups of similar size. To shorten total walking distance, it will happily put several stops inside one big, spread-out group and share one stop between several small groups.

### 2.9 Grading the grouping: NMI and ARI

k-Means labels its groups 0 to 14, but "group 3" doesn't mean "venue 3". The labels are arbitrary. So we need scores that compare *who is grouped with whom* and ignore the label numbers.

- **NMI** (Normalized Mutual Information). *"If I know someone's group, how much does that tell me about their venue?"*
  - **0** = nothing at all
  - **1** = everything (perfect match)
- **ARI** (Adjusted Rand Index). *"Take any two people. Do our groups and the real venues agree on whether they belong together?"*
  - **0** = no better than random guessing
  - **1** = perfect
  - It's usually lower than NMI, and stricter when big groups get merged.

### 2.10 Naming each group (majority vote) and "orphan" venues

- **What it is.** To say whether an individual person is "right" or "wrong", each group needs a venue name. We use **majority vote**: name each group after the venue most of its members come from. A person is **correct** if their group's name equals their venue.
- **The catch.**
  - Two groups can both end up named after the same big venue.
  - A small venue might not be the majority in *any* group. We call that an **orphan venue**. Every one of its people then counts as wrong, even if the positions were fine.

### 2.11 k-core pruning: removing people with too few co-authors

- **What it is.** A **k-core** is what's left after you repeatedly remove everyone with fewer than *k* connections, until everyone left has at least *k*. You have to repeat because removing someone lowers their neighbours' counts.
- **Comparison.** Keeping only the club members who have at least 5 friends in the club, checking again after each departure.
- **Why we need it.** Someone with only one or two co-authors gives the walker almost nothing to learn from, so their numbers would be mostly noise.

### 2.12 Spectral clustering: the older method we compare against

- **What it is.** A mathematical method from before deep learning. It looks for the cheapest ways to cut the network into groups, meaning cuts that break as few lines as possible. No learning or training is involved.
- **Comparison.** Splitting a friend network by snipping the fewest friendships.
- **Why we need it.** Every new method needs a **baseline**: an older or simpler method to compare against, so we can show the new one actually adds something.
- **One important detail: row normalisation.** Spectral clustering gives every person a short list of coordinates, then sorts them with k-Means. The textbook version (Ng, Jordan & Weiss) first rescales every person's coordinate list to length 1. Without that step, a few people on the edge of the network get extreme coordinates and dominate the sorting. We ran both versions, and the difference is huge (Part 5.1).

### 2.13 The classifier test: learning from some answers, predicting the rest

- **What it is.** Sorting (k-Means) never looks at the answer key. The DeepWalk and Node2Vec papers test their numbers differently:
  1. Show a simple predictor, called a **classifier**, the venues of *some* people.
  2. Let it learn the link between numbers and venue.
  3. Ask it to predict the venues of people it hasn't seen.

  Ours is **logistic regression**, one of the simplest classifiers. It learns straight dividing boundaries between groups.
- **Comparison.** Studying with the answer key for half the exam, then sitting the other half.
- **Words you'll see:**
  - **5-fold cross-validation.** Split the people into 5 equal parts. Train on 4, test on the 5th. Repeat so every part is the test once. Every person gets predicted exactly once, by a model that never saw their answer.
  - **Accuracy** (the same as **micro-F1** in our setting). The share of people predicted correctly. Big venues dominate this number.
  - **Macro-F1.** A score from 0 to 1 computed separately for each venue, then averaged, so small venues count as much as big ones.
  - **Neighbour vote.** A no-learning comparison: guess a person's venue as the most common venue among their co-authors whose venues we know.
- **Why we need it.** It separates two questions. *Is the venue information in the numbers at all?* And *can k-Means find it?*

### 2.14 Randomness, seeds and wobble

- **What it is.** Walks and training involve random choices. A **seed** is a number that is supposed to fix those random choices, so a rerun makes the same choices. In our setup it doesn't fully work:
  - **Node2Vec's walks aren't repeatable.** The `node2vec` library applies the seed only in the main Python process, but with 8 workers the walks are generated in 8 separate processes that never receive it.
  - **Training also varies.** Word2Vec training uses 8 processor cores racing in parallel, and who finishes first changes each time.
  - So retraining with the "same seed" gives *slightly* different numbers.
- **Comparison.** Eight people rolling dice at once, each with their own dice, writing results in whatever order they finish.
- **Why we need it.** That's why we don't trust a single run. The "3 seeds" in script `08` are really **3 independent training runs**, and we report the **average ± typical spread**, not the single best run. Scripts that only *read* a saved set of positions give exactly the same result every time.

### 2.15 Graph neural networks (GNNs): the next step after our methods

We didn't build a GNN, because this project focuses on DeepWalk and Node2Vec. But GNNs are the standard tool today, so it helps to know where our methods sit relative to them.

- **What it is.** A GNN computes each person's numbers in **rounds**, called **layers**. In each round, every person:
  1. collects the current numbers of all their direct co-authors (these are the "**messages**", hence **message passing**)
  2. combines them with their own numbers
  3. passes the result through a small learned formula

  After 1 round, a person's numbers reflect their co-authors. After 2 rounds, their co-authors' co-authors, and so on.
- **Comparison.** Before a vote, everyone asks their friends' opinions, then updates their own. Repeat twice and you've heard, indirectly, from friends of friends.
- **How it differs from DeepWalk and Node2Vec:**

  | | DeepWalk / Node2Vec (ours) | GNN (e.g. GCN, GraphSAGE) |
  |---|---|---|
  | What's learned | one fixed list of 128 numbers per person, stored in a table | a *formula* that turns neighbours' numbers into a person's numbers |
  | Called | "shallow" embedding | "deep" (several layers) |
  | Uses extra information about each person (e.g. paper titles) | no, only the lines | yes, normally, and that's a big part of its strength |
  | Uses the answer key during training | no (unsupervised) | usually yes, for some people (semi-supervised) |
  | New person joins | must retrain | can often just apply the formula |

- **The history.** The first GNN papers appeared around 2005–2009 (Gori et al.; Scarselli et al.), before the deep-learning boom. DeepWalk (2014) and Node2Vec (2016) brought ideas from word embeddings to networks. Modern GNNs such as GCN (2017) and GraphSAGE (2017) came right after and are now the standard tool.
- **Why we didn't use one:**
  1. This project focuses on DeepWalk and Node2Vec.
  2. The SNAP DBLP file has **no extra information about people**, only the lines, so a GNN would lose one of its main advantages.
  3. A GNN trained on venue labels answers a different question ("can we predict venues from some known venues?") than ours ("does the network *alone* contain venue information?").
- **What our results suggest about GNNs.** Our **neighbour vote** (5.7) is basically **one round of message passing with no learning**: look at your co-authors' known venues and take the most common one. It got **84.5%**, better than the learned positions (73.6%). And scripts `10` and `14` showed the useful information sits in a person's *direct* co-authors, while `17` ruled out bridge position (5.3). Both point the same way: a method that gathers information from neighbours, which is exactly what a GNN does, should do well here **when many venues are known**. This matches a published finding that simple neighbour-based guessing can match or beat GNNs (Huang et al., 2021, Appendix C). **We didn't test a GNN**, so this is a suggestion for future work, not a result.

### 2.16 "Depth-first vs breadth-first": the same idea in three places

The words **depth-first (DFS)** and **breadth-first (BFS)** come up in this project with slightly different meanings, and they're easy to mix up.

| Where | "Breadth-first" means | "Depth-first" means |
|---|---|---|
| **Searching a network** (the original meaning) | visit all your direct neighbours first, then their neighbours | follow one path as far as it goes, then back up |
| **Node2Vec's walker** (2.6) | big q: the walk stays among the starting person's neighbours ("homebody") | small q: the walk moves further away ("explorer") |
| **A GNN's message passing** (2.15) | each round collects from *all* direct neighbours at once, so every round is breadth-first | how far information travels depends on the **number of rounds (layers)** |

**The link to our result.** The Node2Vec authors say BFS-like walks capture a person's **role** (e.g. being a hub or a bridge), and DFS-like walks capture **homophily**: being similar to the people you're connected with, and so sitting in the same group. Our sweep found **small q (DFS-like) works best** (5.2). So in co-authorship, **venue membership behaves like homophily, not like a role.** The betweenness result (5.3) points the same way: being a bridge, which is a role, doesn't predict being placed wrongly.

**Careful:** Node2Vec's walks and a GNN's message passing are different mechanisms. The connection between them is only an analogy.

### 2.17 How much computing each step costs

Some ways of analysing a network take time like **O(n²)**. That means "grows with the square of the number of people". Double the people and it takes 4 times as long. Any method that compares **every pair of people** is like that. For our 14,188 people there are about **100 million pairs**. For the full DBLP network (317,000 people) there would be about **50 billion**.

Random-walk embeddings avoid this. They only follow existing lines, so the work grows **in step with the number of people** (called **linear**, O(n)).

How each of our steps compares:

| Step | Rough cost | What we did about it |
|---|---|---|
| Random walks (`02`, `04`) | linear: 14,188 people × 10 walks × 80 steps ≈ 11 million steps | nothing needed |
| Word2Vec training | linear in the number of walk steps | nothing needed |
| k-Means | linear per round | nothing needed |
| t-SNE | the exact version is O(n²); scikit-learn uses a faster approximation | drew only 5,000 random people anyway (2.7) |
| Spectral clustering (`09`) | needs eigenvectors of a 12,547 × 12,547 table; fine here only because the table is mostly zeros (sparse) | ran on the main piece only |
| Exact betweenness (`17`) | about (people × lines), far more than the walks | **estimated from 1,500 sampled starting people** (about 12%) |
| Average distance between people (`16`) | one search from every person | **estimated from 500 sampled starting people** |

**Pros and cons:** the embeddings scale well to large networks, and that's one reason to use them. The classic network measures (exact betweenness, all distances) had to be *estimated* even at our size, so some of our numbers are estimates.

---

## Part 3. The data, step by step

### 3.1 The three files SNAP offers

SNAP is Stanford's public collection of network datasets. The DBLP page is <https://snap.stanford.edu/data/com-DBLP.html>. It offers three downloads:

| File | What's inside | Used? |
|---|---|---|
| `com-dblp.ungraph.txt` | The network: one "person A – person B" line per co-author pair. 317,080 people, 1,049,866 lines. | **Yes**, as the input |
| `com-dblp.all.cmty.txt` | All 13,477 communities | No |
| `com-dblp.top5000.cmty.txt` | The 5,000 best-quality communities. 93,432 people, 112,228 memberships. | **Yes**, as the answer key |

People are anonymous numbers, not names.

**Why the "top 5,000" and not all 13,477?**
- **The dataset's creators already filtered it.** They scored every community on six quality checks. One example is how few of a group's connections lead outside it. The top-ranked communities all scored well, then quality dropped off quickly, so they kept the best 5,000. The rest include many weak "communities": tiny fragments, or venues whose members barely write together. Those make poor answer keys.
- **It's the standard choice** in research that uses this dataset.
- **We only needed the 15 biggest communities anyway.**

The full file exists for completeness, for anyone studying small groups.

One caveat: our 15 are the biggest *within the top 5,000*. They aren't necessarily the biggest of all 13,477.

### 3.2 Cleaning the files (script `00`)

Script `00` turns the raw files into two simpler ones:
- **`dblp_edges.txt`**: the same network, with the four title lines at the top removed.
- **`dblp_labels.csv`**: one row per person saying which venue they belong to.

Each venue's ID number is simply **its line number in the community file, counting from 0**. So venue 4972 is on line 4,973 when you open the file in an editor, which counts from 1.

**The "one venue per person" rule.** In the raw file, **13,897 people (14.9%) belong to two or more venues**. Later steps need exactly one label per person, so the conversion keeps **the first venue in which a person appears in the file** and drops the rest.

We didn't choose this rule. It came from the original conversion, and we worked it out afterwards (script `12`, confirmed by script `00`). It has side effects:
- **77 venues disappear completely.** All their members were listed in an earlier venue first, so only 4,923 of the 5,000 venues keep anyone.
- **People get pulled away from the big venues.** The file happens to list the biggest venues near the *end*, so someone in a big venue and a small one usually gets the small one. Our 15 venues lost between 7% and 44% of their members this way.
- **Our 15 are still the true top 15.** Script `12` checked that the 15 we kept really are the 15 biggest in the file.
- **People who also publish in smaller venues mostly drop out.** They get the smaller venue's label and are filtered out in the next step. That's why only 0.9% of our final people belong to any venue outside our 15.
- **Some double memberships remain.** 15.9% of our final people (2,253) belong to two or more of our 15 venues but carry only one label.

### 3.3 Making a manageable network (script `01`)

317,000 people is a lot for a laptop. And "tell apart 5,000 overlapping groups" isn't a clean question. So we cut the network down:

1. Start with the whole network.
2. Keep only people with at least 5 co-authors (the "5-core").
3. Keep only people whose venue is one of the **15 biggest**.
4. Keep only the lines between people who are still left, and drop anyone left with no lines at all.
5. Keep only people with at least 3 co-authors *among those left* (the "3-core"). Step 3 removed some of their co-authors, so this second clean-up is needed.
6. Renumber everyone 0, 1, 2, … so the numbering has no gaps.

**Result: 14,188 people and 62,303 lines, in 15 venues.** Our target was more than 10,000 people and 30,000 lines, so this passes comfortably.

**Why 15?** With only the top 5 venues, just 6,309 people and 23,181 lines survived, which is too few. Those 5 venues have 20,162 people, but only 8,485 of them pass the first clean-up (step 2). With so few venues kept, many of their co-authors are then removed too, and the second clean-up (step 5) cuts the group down to 6,309. We tried 10 to 40 venues. 15 was the smallest number that comfortably met our target while keeping the problem a manageable 15-group sort.

### 3.4 Islands in the network

Our cut-down network isn't one connected piece. It has **227 separate pieces** (script `check_components.py`):
- **The main piece** holds **12,547 people and 56,975 lines**, which is 88.4% of everyone.
- **The other 226 are small islands.** The biggest has only 39 people.

Islands cause two problems:
- **The walker can never leave an island,** so island people are never positioned relative to the main network. Their numbers aren't reliable.
- **The older spectral method breaks** when the network has many separate pieces (Part 8).

So from script `09` onwards, we work on the main piece only (except `16`, which describes both).

### 3.4b What the network looks like (script `16`)

| | All 14,188 | Main piece |
|---|---|---|
| People / lines | 14,188 / 62,303 | 12,547 / 56,975 |
| Density (share of all possible lines that exist) | 0.0006 | 0.0007 |
| Co-authors per person: average / median / most | 8.8 / 6 / 130 | 9.1 / 6 / 130 |
| Transitivity ("are my co-authors' co-authors also mine?") | 0.65 | 0.63 |
| Average clustering (the same idea, averaged per person) | 0.76 | 0.73 |
| Clustering a random network of the same density would have | 0.0006 | 0.0007 |
| Average number of steps between two people (estimated) | — | about 7.5 |
| Longest shortest path (diameter) | — | at least 21 |

What this tells you:
- **Very sparse.** Each person is linked to under 0.1% of everyone else.
- **Uneven.** Most people have about 6 co-authors, a few have up to 130.
- **Extremely clustered.** Average clustering 0.73, about 1,000 times the 0.0007 a random network would have. A person's co-authors usually also write with each other. This is why random walks stay inside tight local groups, and why DeepWalk and Node2Vec work here. It also explains why the neighbour vote does so well.
- **Moderately short paths.** About 7–8 steps apart on average. That's short for 12,547 people, but longer than a random network of this size would give (about 4 steps). So the network is highly clustered with short-ish paths, but not a classic small world. Cutting the network down to 15 venues probably stretched it a little.
- **It keeps the original's character.** SNAP reports an average clustering of 0.63 and a diameter of 21 for the whole DBLP network. Ours is 0.73 (both are extremely high), and our diameter lower bound is also 21. (Don't mix this up with our *transitivity*, which happens to be 0.63 too; it's a different measure.)
- **Two estimates.** The average path length was estimated from 500 random starting people, and the diameter is a lower bound, because exact values take too long to compute at this size.

### 3.5 Two groups of people: always say which one

| Group | Size | Used in scripts |
|---|---|---|
| **All 14,188** (the whole cut-down network) | 14,188 people, 62,303 lines | `02`, `04` (training), `03`, `05`, `06`, `07`, `08`, the whole-network checks in `12`, and `16` |
| **Main piece only** | 12,547 people, 56,975 lines | `09`, `09b`, `10`, the H2 re-check in `12`, `13`, `14`, `15`, `16`, `17` |

Scores on the main piece come out higher, because the unreliable island people are gone. **Never compare a number from one group with a number from the other.** So always check which group a table uses.

---

## Part 4. What each script does

Run them in number order. There is no `11`: it was replaced by `12`.

| Script | What it does, in plain words | Main output | What we learned |
|---|---|---|---|
| `00_convert_snap.py` | Cleans the raw SNAP files and writes the two clean files (overwriting any old copies). | `dblp_edges.txt`, `dblp_labels.csv` | The files it produces match our originals exactly (checked in the rerun, Part 5.9), so the project can be rebuilt from the original download. |
| `01_get_data.py` | Cuts the network down to 15 venues (Part 3.3). | `subgraph_edges.txt`, `node_labels.csv` | 14,188 people, 62,303 lines |
| `02_deepwalk.py` | Makes DeepWalk positions: random walks, then Word2Vec. | `emb_deepwalk.npy` | 14,188 people × 128 numbers |
| `03_tsne_deepwalk.py` | Draws a 2D picture of the DeepWalk positions for 5,000 people. | `tsne_deepwalk.png` | A picture only |
| `04_node2vec.py` | Makes Node2Vec positions with p = 1, q = 0.5. **This is the Node2Vec file every later script uses.** | `emb_node2vec.npy` | 14,188 × 128 |
| `05_tsne_node2vec.py` | Same picture for Node2Vec, same 5,000 people. | `tsne_node2vec.png` | A picture only |
| `06_evaluate.py` | Sorts each set of positions into 15 groups with k-Means and grades them. | `results_main.csv` | NMI about 0.38–0.40 on all 14,188 |
| `07_sweep.py` | Tries 10 settings of p and q. Each needs a fresh training, so this is the slowest script. | `results_pq.csv`, `results_pq.png` | Small q (explorer) is best; p barely matters |
| `08_stability_check.py` | Trains the best setting (p = 1, q = 0.25) 3 times, with seeds 42, 43, 44: 3 independent runs. | `results_best_stability.csv` | NMI 0.391 ± 0.020 |
| `check_components.py` | Counts the separate pieces. | printed only | 227 pieces; the main one has 12,547 people |
| `09_spectral.py` | Runs the older spectral method on the main piece, and re-grades DeepWalk and Node2Vec on the same people. | `results_baseline_lcc.csv` | Spectral 0.095 vs Node2Vec 0.445 |
| `09b_spectral_normalized.py` | Runs spectral again two ways on the same people: as in `09`, and with the textbook row-normalisation step. | `results_spectral_variants.csv` | Without it 0.095, with it 0.372 |
| `10_failure_analysis.py` | Marks every person right or wrong, then tests two guesses about who gets it wrong. | `results_failure_nodes.csv`, `failure_analysis.png` | 47.1% wrong overall. Popular people aren't harder; people between venues are |
| `12_true_membership.py` | Goes back to the raw file to see people's *real*, possibly multiple, venues, and re-checks the finding above. | `results_true_membership.csv`, `results_h2_recheck.csv` | The finding holds even without the double-membership people |
| `13_confusion_matrix.py` | Builds a 15 × 15 table of "which venue ended up in which group". | `confusion_matrix.png`, `results_confusion_counts.csv`, `results_venue_summary.csv` | Four venues got no group; two pairs of venues are tangled |
| `14_classifier.py` | Grades the positions the way the original papers do, with a classifier, plus the neighbour-vote comparison. | `classifier_curve.png`, `results_classifier.csv`, `results_classifier_venues.csv`, `results_classifier_curve.csv` | 73.6% correct vs 52.9% for k-Means; neighbour vote 84.5% |
| `15_export_gephi.py` | Exports the main piece, with venue, co-author count and right/wrong for every person, as a file the drawing program Gephi can open. | `gephi_giant_component.gexf` | A drawing of the network itself |
| `16_network_stats.py` | Describes the network: size, density, clustering, path lengths. | `results_network_stats.csv` | Very sparse, extremely clustered (average clustering 0.73 vs 0.0007 for random) |
| `17_betweenness.py` | Tests whether "bridge" people, who sit on paths between groups, are placed wrongly more often. | `results_betweenness.csv`, `results_betweenness_within_degree.csv` | No: bridges aren't harder |

---

## Part 5. What we found

This is the chain of discoveries, in order. Each one raised the question the next one answers. Exact numbers are in Appendix A.

### 5.1 It partly works

On the main piece, sorting the learned positions into groups gets **NMI ≈ 0.42–0.45** (DeepWalk 0.421, Node2Vec 0.445). We compared this with the older spectral method in two versions:

- **Spectral as first run (script `09`): 0.095.** It failed in an instructive way: it put **94.6% of everyone into a single group** and cut off 14 tiny fringe groups of 13–109 people. The cheapest cuts in a real co-authorship network are small outer clusters, not whole research communities.
- **Spectral with the textbook row-normalisation step (script `09b`): 0.372.** One standard step fixes most of the problem, because it stops those fringe people from dominating. It's still lopsided, though: its biggest group has 4,418 people, while no real venue has more than 1,530.

So the learned positions **still win against the fair baseline**, by about 0.07 NMI (0.445 vs 0.372) and more clearly on ARI (0.298 vs 0.171). The margin is real but modest.

So the learned positions clearly capture venue structure, but far from perfectly. The t-SNE pictures agree: some venues form clean islands, others blur together.

### 5.2 Explorer walks work better

With p fixed at 1, the score drops steadily as q goes up: **0.413 at q = 0.25, down to 0.355 at q = 4**. Changing p barely matters.

This fits the Node2Vec authors' explanation. Explorer walks (small q) capture "which group you belong to". A venue is a group bigger than your immediate circle, so a walker that ranges further sees more of it.

But the score also wobbles by about ±0.02 between training runs, so we report **0.391 ± 0.020** for the best setting (three runs), not its luckiest run (0.4134). With the three extra runs from the full rerun (Part 5.9), six runs give **0.403 ± 0.019**.

### 5.3 Who gets placed wrongly? Not the popular people

We tested two guesses:

- **Guess 1 (H1): "Popular people, with many co-authors, are harder."** **Wrong.** The error rate is about the same across all levels of popularity, and slightly *lower* for the most popular.
- **Guess 2 (H2): "People whose co-authors are mostly in *other* venues are harder."** **Right.** We measured each person's **neighbour agreement**: the share of their co-authors who have the same venue label.
  - 0–25% agreement: 77.9% wrong
  - 75–100% agreement: 40.9% wrong

  Their walks drift into other venues, so their positions land between groups.

- **Follow-up to guess 1: "People who act as *bridges* between groups are harder."** **Also wrong.** Guess 1 used the *number* of co-authors. **Betweenness** measures something different: how often a person sits on the shortest paths *between* other people, i.e. how much of a bridge they are (script `17`).
  - It really is a different measure: only weakly linked to co-author count (ρ = 0.33).
  - Bridges do have more co-authors in other venues (ρ = −0.38 with neighbour agreement).
  - But they're **not placed wrongly more often**. Error by betweenness quarter goes 49%, 53%, 38%, 49%: no trend. Comparing people with the *same* number of co-authors, high vs low betweenness differs by −9 to +2 points, with no consistent direction.
  - The third quarter's dip to 38% has no clear explanation, so don't read anything into it. Betweenness was estimated from 1,500 sampled starting points, not computed exactly.

**Together:** neither being popular (degree) nor being a bridge (betweenness) makes someone harder. What matters is **who your immediate co-authors are**: what share of them are in your own venue. That makes guess 2 more precise, and it fits the neighbour-vote result (5.7): the information about someone's venue sits in their direct co-authors.

### 5.4 Checking guess 2 wasn't a label accident

**The worry:** someone in venues A *and* B, labelled only A, naturally has co-authors from both, so their agreement is low. If they get placed with B, that's marked wrong, even though B is also one of their venues. So guess 2 might just be a side effect of the one-label rule.

**The check (script `12`):** we looked up everyone's real venues in the raw file.
- **The worry was partly true.** 43.7% of the lowest-agreement people really are in two or more venues, against 7.6% of the highest.
- **But guess 2 still holds.** Among people in **only one** venue, error still falls from 67.7% in the lowest-agreement group to about 40% above 50% agreement, where it levels off. About three-quarters of the effect survives.

### 5.5 Why even "easy" people are wrong 40% of the time

Even people whose co-authors almost all share their venue are wrong about 40% of the time, and they make up 55% of all mistakes. The 15 × 15 table (script `13`, `confusion_matrix.png`) shows three reasons:

1. **k-Means ran out of bins.** It gave one big venue (4867) three groups, and two others (4753 and 3202) two each. That used 7 groups on 3 venues, leaving **four venues (4335, 3888, 4430, 4142) with no group at all**. Every one of their people counts as wrong: 1,681 mistakes, 28% of the total. *Which* venues end up without a group depends on the run: in the rerun (Part 5.9) it was five venues, with 3888, 4430 and 4142 in both lists. The mechanism is reliable, the exact list isn't. This is k-Means' "similar-sized groups" habit from Part 2.8. The saddest case is venue 4142: 88% of its people's co-authors are inside the venue, yet all its people are marked wrong, because they sit in a mixed group where bigger venues outvote them.
2. **Two pairs of venues are tangled in the network itself.** About 24% of venue 4790's lines go to venue 4867. Venues 4218 and 4658 share about 20–24%. Between two typical venues the figure is 0.4%. Walkers pass freely between such pairs, so their positions overlap.
3. **One "junk drawer" group.** One group holds 1,375 people, and no single venue makes up more than 16% of it.

Two measurements back this up:
- **Across every pair of venues,** the more lines two venues share, the more often one gets mistaken for the other. The link is strong and very unlikely to be chance (Appendix A.8).
- **Across the 15 venues,** the more a venue keeps its lines to itself, the fewer mistakes it gets (ρ = −0.65 in our run). **Treat this one as unstable:** in the rerun it dropped to −0.38 and was no longer significant. With only 15 venues, it depends on which venues happen to lose their group. The pair-level link above was the same in both runs (0.54), so that's the one to rely on.

### 5.5b Seeing it in a drawing of the network (Gephi)

We drew the main piece (12,547 people) in **Gephi**, a free network-drawing program, using the file from script `15`. Gephi's **ForceAtlas2** layout treats lines as springs and people as magnets that push apart, so people with many shared co-authors end up close together. This layout uses **only the network**, not our embeddings, so it's an independent view.

We made two pictures with the **same layout**, coloured differently:

1. **`gephi/network_by_venue.png`: coloured by venue.**
   - Venues 4790 (red) and 4867 (blue) are mixed together in the lower lobe.
   - Venues 4218 (cyan) and 4658 (yellow) overlap on the left.
   - Venue 4527 (pink) forms its own separate lobe.

   These are the same two tangled pairs the 15 × 15 table found (5.5, point 2). So the tangling is visible in the network itself, before any embedding.

2. **`gephi/network_by_correctness.png`: coloured by k-Means result** (red = placed wrongly, grey = correct; lines drawn in plain grey so they don't exaggerate the red). It shows **two kinds of mistake**:
   - **Scattered red mixed with grey** in the dense centre and the lower lobe, where venues mix. This is guess 2 (5.3) in a picture: people surrounded by other venues get placed wrongly.
   - **Solid red clumps** on the outer arms. These are tight groups that hang together well, but they were counted wrong as a whole. That fits the "ran out of bins" problem (5.5, point 1): k-Means kept the group together but its cluster was named after a different venue.
   - The dense area just right of the centre is almost all grey: k-Means does well there.

**How much this shows:** the pictures *illustrate* the numbers, they don't prove anything on their own. The drawing is consistent with guess 2 and the tangled pairs, but the actual evidence is the numbers (77.9% vs 40.9%; 20–24% shared lines vs 0.4%). We also didn't check which venue each solid red clump belongs to, so the clumps fit the orphan-venue effect but aren't confirmed orphan venues.

### 5.6 The positions know more than k-Means shows

We then graded the *same* Node2Vec positions with the classifier test (script `14`). It gets **73.6% right, against 52.9% for k-Means.** So a lot of the "mistakes" above were k-Means' fault, not the positions':
- **The four venues with no group are rescued.** They go from 0% to about 63% correct on average, and venue 4142 reaches 88.1%.
- **The two tangled pairs stay confused.** The classifier's four most common mistakes are exactly those two pairs, mixed up in both directions. So that confusion really is in the positions, and in the network.

### 5.7 The surprise: asking your co-authors works best, *if* you know enough answers

The simple **neighbour vote**, which guesses a person's venue from their co-authors' known venues with no learning at all, gets **84.5% right**. That beats both learned methods.

The learning curve shows when each approach wins:

| How many people's venues are known | Node2Vec + classifier | Neighbour vote |
|---|---|---|
| 10% | **63.8%** | 46.6% |
| 30% | 69.6% | **72.0%** |
| 50% | 72.0% | **80.3%** |
| 90% | 74.0% | **84.8%** |

**Why?** In this network, **your direct co-authors are the strongest clue to your venue**: 63% of people have more than three-quarters of their co-authors in their own venue. Neighbour vote uses that clue directly, but it needs those co-authors' answers. With only 10% of the answers known, almost half of the people (47%) have no co-author with a known venue, and it collapses. The learned positions are made **without any answers**. They blend a wider neighbourhood, which blurs the sharp "direct co-author" signal, but they still work well when answers are scarce.

**This also sharpens 5.5.** The tangled pairs are tangled *at the scale of long walks*, but among *direct* co-authors most people still sit with their own venue: neighbour vote gets 82.5% of venue 4790 right.

### 5.8 The answer to the research question

**How we ask the question.** As a *measurement*, not a yes/no question. The honest answer to a yes/no question would only be "partly". A "to what extent" question is answered with numbers:

> **Research question:** To what extent do venue-based communities correspond to the structure of the co-authorship network, and how much of that structure can DeepWalk and Node2Vec recover from co-authorship links alone?

**The answer, as four findings.** Every one has a number behind it, and every one held up in the full rerun (Part 5.9). (The row-normalised spectral score, 0.372, came after the rerun, but it doesn't involve training, so it doesn't wobble; and the rerun's embedding score, 0.437, still beats it.)

> 1. **Venue membership is strongly visible in the network at the level of direct co-authors.** A person's venue can be predicted from their co-authors' venues **84.5%** of the time.
> 2. **The embeddings capture most of this structure.** From co-authorship links alone they reach **73% classification accuracy**, against 12% for guessing the biggest venue. They also beat properly set-up spectral clustering (NMI 0.445 vs 0.372).
> 3. **The match breaks down in two identifiable places.** People whose co-authors mostly belong to other venues are misplaced **78%** of the time, against **41%** for well-embedded people. And two venue pairs (4790/4867 and 4218/4658) share **20–24%** of their lines, against 0.4% for a typical pair, so the network itself doesn't separate them.
> 4. **Much of the apparent mismatch comes from the sorting method, not the network.** k-Means gets **53%** right, while the same embedding holds enough information for **73%**.

**Two supporting points:**
- **No reliable difference between Node2Vec and DeepWalk.** The comparisons go both ways (e.g. on all 14,188 people DeepWalk had the higher NMI, Node2Vec the higher ARI), the gaps are the same size as the run-to-run wobble, and in the rerun the order flipped for clustering NMI on all 14,188 people and for classification accuracy.
- **The embeddings' real advantage is working with few known answers.** With only 10% of venues known, they get 64% right against 47% for the co-author vote. With most venues known, the vote wins.

**Why this is more useful than a plain "yes".** "Yes, embeddings recover venues" is the easy claim, and it doesn't survive a close look. This answer says *how well* (73%), *where it fails* (people between venues, two tangled pairs) and *which part of the pipeline is responsible* (k-Means, not the embedding). That's four findings, each backed by a number and each reproduced.

### 5.9 The full rerun: checking it all again

After the analysis was finished, the whole pipeline (scripts `00` to `14`, including `check_components.py`) was rerun from scratch in a separate folder, starting from only the two raw SNAP files. The original folder was left untouched, and all official numbers in this guide and the report come from it. The rerun took about 34 minutes; the p,q sweep alone took 18. Scripts `09b`, `15`, `16` and `17` were written after the rerun, so they weren't part of it. None of them trains positions.

**What matched exactly, or almost exactly** (everything that doesn't involve training):
- the cleaned files, the 14,188-person network (every line and label), the 227 pieces, and all the double-venue facts from script `12`
- the spectral result (0.0951)
- neighbour vote (84.5%); 3 of 12,547 people flipped because of tie-breaking, caused only by a different line order in the edge file

**What moved a little** (everything that retrains positions), as expected:
- main-piece NMI: Node2Vec 0.445 → 0.437, DeepWalk 0.421 → 0.418
- k-Means error: 47.1% → 47.4%; classifier on Node2Vec: 73.6% → 73.2%
- the best setting's three new runs: 0.424, 0.410, 0.410. Together with the original three, **six independent runs give NMI 0.403 ± 0.019** (range 0.377–0.424)

**What held:** small q is best; popular people aren't harder (guess 1 still wrong); people between venues are harder (guess 2 still right, also for one-venue people); the classifier beats k-Means by about 20 points; the classifier's top mistakes are still 4790↔4867 and 4218↔4658; neighbour vote still loses at 10% known answers and wins from 30% up.

**What didn't hold:**
- the per-venue link between self-containment and error (−0.65 → −0.38, not significant)
- the Node2Vec vs DeepWalk ordering (flipped for NMI on all 14,188 people and for classification accuracy)
- the exact list of venues left without a group (4 → 5 venues)

**What this shows:** the data steps reproduced exactly, the learned results stayed within the run-to-run variation, and the main conclusions held.

---

## Part 6. How to run everything

### 6.1 What you need

| Item | Our setup |
|---|---|
| Computer | ASUS ROG Zephyrus G14: 8-core AMD Ryzen 9 4900HS, 16 GB memory. The graphics card isn't used; everything runs on the main processor. |
| System | Windows, with Ubuntu Linux running inside it through WSL |
| Python | Version 3.12, in a conda environment called `nodeembedding` (a separate, self-contained Python install for this project) |
| Libraries | `networkx` (networks), `pandas` (tables), `numpy` and `scipy` (maths), `scikit-learn` (k-Means, classifier, scores), `gensim` (Word2Vec), `node2vec`, `matplotlib` (charts) |
| Project folder | `nodeembedding` (run every command from inside it) |

To set up the same environment:

```bash
conda create -n nodeembedding python=3.12
conda activate nodeembedding
pip install -r requirements.txt
```

### 6.2 What's in the folder

```
nodeembedding/
├── 00_convert_snap.py … 17_betweenness.py  the numbered scripts (includes 09b; no 11)
├── check_components.py                     counts the separate pieces
├── data/
│   ├── com-dblp.ungraph.txt                raw network, downloaded from SNAP
│   ├── com-dblp.top5000.cmty.txt           raw communities, downloaded from SNAP
│   ├── dblp_edges.txt, dblp_labels.csv     made by 00
│   ├── subgraph_edges.txt, node_labels.csv made by 01
│   ├── emb_deepwalk.npy (+ _nodes.txt)     DeepWalk positions, made by 02
│   └── emb_node2vec.npy                    Node2Vec positions, made by 04
├── results_*.csv                           result tables
├── *.png                                   pictures and charts
├── gephi/
│   ├── gephi_giant_component.gexf          network file for Gephi (not in the repo; run 15 to create it)
│   ├── nodeembedding(network_by_*).gephi   two saved Gephi projects (layout + colours)
│   └── network_by_*.png                    the two network pictures
├── docs/                                   this guide and the report
└── requirements.txt                        library versions
```

### 6.3 Running it

**Warning first:** `02`, `04`, `07` and `08` retrain positions. If the `.npy` files already exist, skip them unless you mean to retrain (see 6.4).

The data isn't included, so first download the two raw files from SNAP (Part 3.1) and unzip them into `data/`. Then open a terminal in the project folder and run the scripts in number order:

```bash
conda activate nodeembedding
python 00_convert_snap.py
python 01_get_data.py
python 02_deepwalk.py
python 03_tsne_deepwalk.py
python 04_node2vec.py
python 05_tsne_node2vec.py
python 06_evaluate.py
python 07_sweep.py            # slowest: trains 10 models
python 08_stability_check.py  # trains 3 runs of the best setting
python check_components.py
python 09_spectral.py
python 09b_spectral_normalized.py
python 10_failure_analysis.py
python 12_true_membership.py
python 13_confusion_matrix.py
python 14_classifier.py       # about 6 minutes
python 15_export_gephi.py
python 16_network_stats.py
python 17_betweenness.py      # a few minutes
```

Each script needs files made by earlier ones, so the order matters:
- `14` needs files from `02`, `04`, `10` and `12`.
- `12`, `13`, `15` and `17` need `10`'s output.
- `15` also needs `12`'s output.

### 6.4 Will I get exactly the same numbers?

- **Yes, exactly:** every script that doesn't train new positions: `00`, `01`, `03`, `05`, `06`, `check_components.py`, `09`, `09b`, `10`, `12`, `13`, `14`, `15`, `16`, `17`. (`16` and `17` give estimates from samples, but the samples are seeded, so they repeat.)
- **Nearly, but not exactly:** the scripts that train positions (`02`, `04`, `07`, `08`). They wobble by about ±0.02 NMI (Part 2.14).

So if you already have trained positions, **don't retrain `02` or `04`** unless you mean to. Every later number shifts a little with each training, so your numbers will be close to the ones in this guide and the report, but not identical.

---

## Part 7. The choices we made and why

| Choice | Why |
|---|---|
| **The DBLP dataset** | It comes with an answer key, so we can *measure* how well the positions recover groups instead of just looking at pictures. It's also a real social network (people who work together). |
| **SNAP's top-5,000 community file** | It's the quality-filtered, standard set. Weak communities make poor answer keys. |
| **The 15 biggest venues** | With 5 venues, too few people survived (6,309, below our target of 10,000). 15 passes easily and keeps the task a clean 15-way comparison. |
| **Removing people with few co-authors** | The walker can't learn anything useful about someone with only one or two connections. |
| **Renumbering people 0, 1, 2, …** | Row 0 of the positions file is person 0, row 1 is person 1, and so on. That makes it easy to match positions with answers, and easy to check. |
| **Using only the main piece from script `09` on** | Island people can't be positioned properly, and the spectral method breaks with 227 pieces. |
| **Telling k-Means to make 15 groups** | It matches the number of venues. This is a simplification: in real life you wouldn't know the right number. |
| **Naming groups by majority vote** | Simple, and each group gets its most likely venue. Script `13` confirmed `10` used it. |
| **Reporting 0.391 ± 0.020, not the best run (0.4134)** | Training wobbles, and the best single run was the lucky one. |
| **Comparisons use q = 0.5, not the tuned 0.25** | The fairer, more cautious choice. The tuned version would only look better, and using 0.5 avoids the criticism "you tuned on the same data you graded on". |
| **The same 5,000 people in both t-SNE pictures** | So any difference between the pictures comes from the methods, not from which people were drawn. |
| **Adding the neighbour-vote comparison** | It tests whether learned positions add anything beyond "ask your co-authors", a question any reviewer would ask. |
| **Keeping the raw SNAP files and script `00`** | The whole project can be rebuilt from the original download. |

---

## Part 8. Problems we ran into

| What went wrong | Why it happened | How we fixed it |
|---|---|---|
| The first cut-down network was too small (6,309 people) | Only 8,485 of the 20,162 people in those 5 venues passed the first clean-up, and many of their co-authors were in other venues | Tried different numbers of venues and chose 15 |
| The spectral script froze and never finished | With 227 separate pieces, the maths has 227 equally "perfect" answers. The solver couldn't tell them apart, so it kept going forever | Ran spectral on the main piece only |
| Error: "Only sparse matrices with 32-bit integer indices are accepted" | The spectral function needs its data stored as smaller whole numbers | Converted that data to 32-bit before calling it |
| Same seed, slightly different results | Training uses 8 processor cores in parallel, and their order varies | Measured the wobble (`08`) and report average ± spread |
| The "people in two venues" check found nobody | The cleaned labels file keeps only one venue per person | Went back to the raw file (`12`) and wrote `00` to document the rule |

---

## Part 9. Honest limitations

What this project can't show, or can only show with a caveat.

1. **One venue per person.** 15.9% of our people belong to two or more of our venues but carry only their first-listed one. The "lenient" score (39.8% vs 47.1% wrong) shows how much this matters.
2. **Some people are missing.** People who also publish in smaller venues mostly got dropped by the one-venue rule. Only 0.9% of our people belong to any venue outside our 15.
3. **Only 15 big venues.** Results may not hold for small venues.
4. **We told k-Means there are 15 groups.** A real situation wouldn't give you that number.
5. **One training run feeds the later scripts.** Scripts `09`–`14` each use one saved set of positions, and retraining moves NMI by about ±0.02. Node2Vec's small lead over DeepWalk is within this wobble.
6. **The later scripts use q = 0.5,** not the tuned q = 0.25.
7. **DeepWalk training shortcut.** We use negative sampling. The original DeepWalk paper used a different shortcut, called hierarchical softmax.
8. **Only two spectral versions were tried:** plain (as scikit-learn does it) and the textbook row-normalised version. Further improvements designed for networks with many fringe groups (for example, "regularized" spectral clustering) weren't tested, so the fair baseline might do a little better still.
9. **Guess 2 shows a link, not a proven cause.** Even the highest-agreement group is still 40% wrong.
10. **Single labels inside the measurements.** Neighbour agreement and the "shared lines between venues" figures are computed from the single labels, so double-venue people make venues look more mixed than they are.
11. **One k-Means seed.** k-Means starts ten times and keeps the best result, but we always used the same seed. A different seed might leave different venues without a group. The shared-lines facts don't depend on this.
12. **The classifier wasn't tuned.** We standardised its input numbers but left the regularisation strength at its default. Also, neighbour vote uses the known venues of a person's co-authors at prediction time, which is a different kind of help from what the learned positions get.
13. **Anonymous people.** We can't say which research fields venues 4790 and 4867 are, so we can't explain *why* they're tangled, only show that they are.
14. **The t-SNE pictures** use 5,000 people and are for looking only.
15. **What a "venue" really is.** Each community is one connected piece of a venue's people, so one venue can become several communities, and we can't tell which. Communities are also connected by design, so the answer key isn't completely independent of the network.
16. **Which 15.** Our 15 are the biggest in the top-5,000 file, not necessarily the biggest of all 13,477 communities.

---

## Appendix A. All the numbers

Every number here comes from a results file in the project folder.

A few words used in these tables:
- **Main piece** means the 12,547 people in the largest connected piece. **All 14,188** means the whole cut-down network.
- **Accuracy (micro-F1)** is the share of people predicted correctly.
- **Macro-F1** is the same kind of score averaged over venues, so small venues count equally.
- **Lenient** means a placement counts as correct if it matches *any* of the person's real venues.

### A.1 The data

| Quantity | Value |
|---|---|
| Whole DBLP network | 317,080 people, 1,049,866 lines |
| Raw venue file | 5,000 venues, 93,432 people, 112,228 memberships |
| People in 2+ venues (raw file) | 13,897 (14.9%) |
| Venues left after the one-venue-per-person rule | 4,923 of 5,000 |
| Our cut-down network | 14,188 people, 62,303 lines, 15 venues |
| Separate pieces | 227 |
| Main piece | 12,547 people, 56,975 lines (88.4% of people, 91.4% of lines) |
| People in 2+ of our 15 venues | 2,253 (15.9%) |

**Network shape (script `16`)**, main piece: density 0.0007; co-authors average 9.1, median 6, most 130; transitivity 0.63; average clustering 0.73 (random network of same density: 0.0007); average path ≈ 7.5 steps (estimated); diameter ≥ 21. For all 14,188: transitivity 0.65, average clustering 0.76, average co-authors 8.8. Full table in Part 3.4b.

### A.2 First grades, all 14,188 people (script `06`)

| Method | NMI | ARI |
|---|---|---|
| DeepWalk | 0.398 | 0.213 |
| Node2Vec (p=1, q=0.5) | 0.383 | 0.231 |

### A.3 Trying different p and q, all 14,188 people (script `07`)

| p | q | NMI | ARI |
|---|---|---|---|
| 1.0 | 0.25 | **0.4134** | 0.2441 |
| 1.0 | 0.5 | 0.4093 | 0.2380 |
| 1.0 | 1.0 | 0.4044 | 0.2149 |
| 1.0 | 2.0 | 0.3678 | 0.1982 |
| 1.0 | 4.0 | 0.3550 | 0.1902 |
| 0.5 | 0.5 | 0.3965 | 0.2031 |
| 0.5 | 1.0 | 0.3934 | 0.1964 |
| 2.0 | 0.25 | 0.4073 | 0.2315 |
| 2.0 | 0.5 | 0.4032 | **0.2548** |
| 2.0 | 2.0 | 0.3753 | 0.1569 |

How to read it:
- **q is the dial that matters.** Smaller q (explorer walks) is better.
- **p barely matters near the best q.** Trying (2.0, 0.25) didn't beat (1.0, 0.25). That's a useful "it didn't help" result.
- **NMI and ARI disagree slightly on the winner.** The differences near the top are smaller than the ±0.02 run-to-run wobble.
- **p = 1, q = 1 is exactly DeepWalk's walker.** It scored 0.404 here, against DeepWalk's own 0.398 in `06`, which is consistent.
- **The same setting can score differently between runs.** (1.0, 0.5) scored 0.409 here and 0.383 in `06`. Nothing changed except the training run. That's exactly the wobble `08` measures.

### A.4 Repeating the best setting 3 times (script `08`)

| Seed | NMI | ARI |
|---|---|---|
| 42 | 0.4134 | 0.2410 |
| 43 | 0.3772 | 0.2293 |
| 44 | 0.3818 | 0.2371 |
| **Average ± typical spread** | **0.391 ± 0.020** | **0.236 ± 0.006** |

The seed-42 run is the same setting as the sweep's best (1.0, 0.25). It reproduced the sweep's NMI (0.4134) but not quite its ARI (0.2410 here, 0.2441 in A.3): the same training wobble. The ± figure uses the numbers in this table.

### A.5 Against the older spectral method, main piece (scripts `09` and `09b`)

| Method | NMI | ARI |
|---|---|---|
| Spectral clustering, as in `09` (no row normalisation) | 0.0951 | 0.0045 |
| Spectral clustering, row-normalised (`09b`) | 0.3716 | 0.1706 |
| DeepWalk + k-Means | 0.4210 | 0.2752 |
| Node2Vec (q=0.5) + k-Means | 0.4454 | 0.2977 |

- **Group sizes, spectral as in `09`:** 11,870, 109, 95, 70, 69, 54, 49, 48, 47, 43, 23, 21, 20, 16, 13
- **Group sizes, row-normalised spectral:** 4,418, 3,345, 1,145, 903, 866, 323, 281, 260, 227, 186, 165, 165, 113, 79, 71
- **Real venue sizes (main piece):** 1,530, 1,465, 1,376, 1,261, 1,235, 1,104, 1,036, 715, 705, 484, 419, 417, 312, 253, 235
- **Caution:** Node2Vec's lead over DeepWalk (0.024 NMI) is about the size of the run-to-run wobble (±0.020). This evidence alone doesn't show that Node2Vec is better.

### A.6 Who gets placed wrongly, main piece (script `10`)

Overall 47.1% are placed wrongly. For comparison, always guessing the biggest venue would be about 88% wrong.

**Guess 1 (H1): error by number of co-authors** (wrong: no real difference)

| Number of co-authors | Error |
|---|---|
| 3–5 (least connected quarter) | 48.2% |
| 6 | 48.4% |
| 7–10 | 48.2% |
| 11–130 (most connected quarter) | 43.6% |

**Guess 2 (H2): error by neighbour agreement** (right)

| Share of co-authors in the same venue | People | Error |
|---|---|---|
| 0–25% | 924 | 77.9% |
| 25–50% | 1,433 | 63.7% |
| 50–75% | 2,244 | 45.9% |
| 75–100% | 7,946 | 40.9% |

Popularity and agreement are almost unrelated (correlation −0.082, where 0 means no relationship), so these are two separate effects. Among the 10 people with the most co-authors, those with agreement of 50% or less were all placed wrongly, and those with 59% or more were all right.

### A.6b Bridges: betweenness vs error, main piece (script `17`)

| Betweenness quarter | People | Error | Median co-authors | Average agreement |
|---|---|---|---|---|
| Q1 (lowest) | 3,137 | 49.1% | 5 | 0.869 |
| Q2 | 3,137 | 52.7% | 6 | 0.859 |
| Q3 | 3,136 | 37.6% | 6 | 0.752 |
| Q4 (highest) | 3,137 | 49.1% | 10 | 0.644 |

**Same number of co-authors, low vs high betweenness:**

| Co-author quarter | Low betweenness | High betweenness | Difference |
|---|---|---|---|
| D1 (fewest) | 52.9% | 47.9% | −4.9 |
| D2 | 46.1% | 46.1% | 0.0 |
| D3 | 51.9% | 42.5% | −9.3 |
| D4 (most) | 43.9% | 45.6% | +1.7 |

Betweenness vs co-author count: ρ = 0.33. Betweenness vs neighbour agreement: ρ = −0.38. Betweenness was estimated from 1,500 sampled starting points.

### A.7 Re-checking guess 2 with real memberships (script `12`)

| Share of co-authors in same venue | Share in 2+ venues | Error, as in `10` | Error, lenient | Error, one-venue people only |
|---|---|---|---|---|
| 0–25% | 43.7% | 77.9% | 52.2% | 67.7% (520 people) |
| 25–50% | 38.7% | 63.7% | 44.1% | 55.1% (879) |
| 50–75% | 24.6% | 45.9% | 36.4% | 39.4% (1,692) |
| 75–100% | 7.6% | 40.9% | 38.6% | 40.3% (7,343) |

"Lenient" counts a placement into *any* of the person's real venues as correct: 39.8% error overall, against 47.1% strict.

### A.8 Where the mistakes come from (script `13`)

| Finding | Number |
|---|---|
| Venues with **no** group of their own ("orphans") | 4335, 3888, 4430, 4142: 1,681 mistakes (28.4% of all 5,911) |
| Venues given 2+ groups | 4867 (3), 4753 (2), 3202 (2) |
| "Junk-drawer" group C11 | 1,375 people; its biggest venue is only 16.4% of it |
| Biggest mix-up | 4790 placed with 4867: 786 mistakes (13.3%). 23.8% of 4790's lines go to 4867 |
| Second tangled pair | 4218 ↔ 4658: 422 + 269 mistakes. 20–24% of their lines cross over |
| Typical share of lines between two venues | 0.4% (median) |
| Mix-ups vs shared lines, all 210 ordered venue pairs (A mistaken for B) | Spearman ρ = 0.54, p ≈ 2 × 10⁻¹⁷ (see note) |
| How self-contained a venue is vs its error | Spearman ρ = −0.65, p = 0.009 |
| Mistakes among people with 75–100% agreement | 3,247 (54.9% of all mistakes) |
| … of which from orphan venues / from the 5 biggest mix-ups | 983 / 1,059. Together 1,842 (56.7%), because some count in both |

> **Note on "Spearman ρ" and "p".** Spearman ρ (the Greek letter rho) measures how strongly two things rise and fall together, from −1 (perfectly opposite) through 0 (unrelated) to +1 (perfectly together). The **p-value** is roughly the chance of seeing a link this strong if there were really no link at all. Tiny p-values, like 2 × 10⁻¹⁷, mean "almost certainly not chance".

### A.9 The classifier test, main piece (script `14`)

**5-fold cross-validation (every person predicted once)**

| Method | Accuracy (micro-F1) | Macro-F1 | Lenient accuracy |
|---|---|---|---|
| Always guess the biggest venue | 12.2% | 0.014 | 12.7% |
| k-Means sorting (from `10`, no answers used) | 52.9% | 0.423 | 60.2% |
| Neighbour vote (no learned positions) | **84.5%** | **0.849** | 90.2% |
| Classifier on DeepWalk | 72.0% | 0.725 | 78.4% |
| Classifier on Node2Vec | 73.6% | 0.739 | 79.7% |

**Per venue, share predicted correctly**

| Venue | People | Got its own k-Means group? | k-Means | Neighbour vote | Classifier on DeepWalk | Classifier on Node2Vec |
|---|---|---|---|---|---|---|
| 4790 | 1,530 | yes | 26.3% | 82.5% | 63.8% | 68.8% |
| 4867 | 1,465 | yes | 73.4% | 86.8% | 71.7% | 75.4% |
| 4658 | 1,376 | yes | 64.8% | 77.6% | 71.3% | 73.0% |
| 4753 | 1,261 | yes | 71.0% | 88.3% | 80.7% | 80.3% |
| 4527 | 1,235 | yes | 83.2% | 95.1% | 88.7% | 90.5% |
| 4972 | 1,104 | yes | 69.8% | 83.4% | 73.3% | 73.1% |
| 4218 | 1,036 | yes | 51.8% | 83.4% | 63.6% | 64.2% |
| 4335 | 715 | **no** | 0% | 74.0% | 55.9% | 56.4% |
| 3984 | 705 | yes | 29.8% | 82.7% | 67.0% | 68.7% |
| 3202 | 484 | yes | 72.5% | 89.9% | 80.8% | 81.4% |
| 3888 | 419 | **no** | 0% | 74.0% | 45.8% | 48.7% |
| 4356 | 417 | yes | 79.9% | 90.6% | 89.0% | 89.0% |
| 4430 | 312 | **no** | 0% | 76.6% | 65.4% | 58.7% |
| 4397 | 253 | yes | 56.5% | 94.1% | 82.6% | 86.6% |
| 4142 | 235 | **no** | 0% | 90.2% | 86.4% | 88.1% |

The four orphan venues average 0% under k-Means and about 63% with the classifier on Node2Vec.

**The classifier's most common mistakes (Node2Vec)**

| Real venue → predicted | Classifier mistakes | Share of classifier mistakes | k-Means mistakes, same pair |
|---|---|---|---|
| 4790 → 4867 | 348 | 10.5% | 786 |
| 4867 → 4790 | 317 | 9.6% | 181 |
| 4218 → 4658 | 289 | 8.7% | 422 |
| 4658 → 4218 | 258 | 7.8% | 269 |
| 4335 → 3984 | 101 | 3.0% | 77 |

Total mistakes: 3,318 for the classifier, 5,911 for k-Means.

**Learning curve (accuracy, averaged over 5 random splits)**

| Share of people with known venue | DeepWalk | Node2Vec | Neighbour vote |
|---|---|---|---|
| 10% | 0.627 | **0.638** | 0.466 |
| 30% | 0.684 | 0.696 | **0.720** |
| 50% | 0.710 | 0.720 | **0.803** |
| 70% | 0.724 | 0.732 | **0.832** |
| 90% | 0.718 | 0.740 | **0.848** |

Macro-F1 shows the same pattern. Results varied by at most 0.015 between the 5 random splits.

### A.10 The figures

| File | Shows | Explained in |
|---|---|---|
| `tsne_deepwalk.png`, `tsne_node2vec.png` | 2D pictures of both sets of positions, coloured by venue | Parts 2.7 and 5.1 |
| `results_pq.png` | NMI against q for each p | Part 5.2 |
| `failure_analysis.png` | error by number of co-authors (guess 1) and by neighbour agreement (guess 2) | Part 5.3 |
| `confusion_matrix.png` | where each venue's people end up; orange = counted correct | Part 5.5 |
| `classifier_curve.png` | classifier vs the comparison methods as more answers become known | Part 5.7 |
| `gephi/network_by_venue.png` | the main piece drawn in Gephi (ForceAtlas2), coloured by venue; shows the two tangled pairs | Part 5.5b |
| `gephi/network_by_correctness.png` | same layout, red = k-Means wrong, grey = correct | Part 5.5b |

The two Gephi pictures were made by hand in Gephi, not by a script, so they can't be regenerated exactly. The two saved Gephi projects in `gephi/` keep the layout.

### A.11 The 15 venues

What each column means: size in the whole DBLP file, and its rank among all 5,000; size after the one-venue-per-person rule; people in our cut-down network; people in the main piece.

| Venue ID | Size in whole file (rank) | After one-venue rule | In our 14,188 | In main piece (12,547) |
|---|---|---|---|---|
| 4972 | 7,556 (1) | 5,765 | 1,154 | 1,104 |
| 4753 | 5,953 (2) | 5,022 | 1,376 | 1,261 |
| 4790 | 4,646 (3) | 3,691 | 1,819 | 1,530 |
| 4658 | 4,194 (4) | 2,860 | 1,395 | 1,376 |
| 4867 | 3,458 (5) | 2,373 | 1,655 | 1,465 |
| 4527 | 3,303 (6) | 2,824 | 1,261 | 1,235 |
| 4335 | 3,154 (7) | 1,767 | 889 | 715 |
| 4218 | 2,771 (8) | 2,181 | 1,094 | 1,036 |
| 4430 | 2,121 (9) | 1,449 | 438 | 312 |
| 3888 | 1,862 (10) | 1,217 | 533 | 419 |
| 4356 | 1,809 (11) | 1,683 | 444 | 417 |
| 3984 | 1,772 (12) | 1,192 | 828 | 705 |
| 4397 | 1,615 (13) | 1,345 | 407 | 253 |
| 4142 | 1,250 (14) | 1,102 | 317 | 235 |
| 3202 | 1,246 (15) | 1,035 | 578 | 484 |

---

## Appendix B. Word list

| Word | Plain meaning |
|---|---|
| **Accuracy (micro-F1)** | The share of people predicted correctly |
| **ARI** | Score for how well two groupings agree on "who belongs together". 0 = random, 1 = perfect |
| **Baseline** | A simpler or older method you compare against, to show the new one adds something |
| **BFS-like / DFS-like** | Staying close to home / exploring far away (Node2Vec's walker) |
| **Classifier** | A predictor that learns from examples with known answers, then predicts new ones |
| **Clustering** | Automatically sorting items into groups |
| **Community** | A group more connected inside than to the outside |
| **Connected piece (component)** | A part of the network where you can travel between any two dots along lines |
| **Cross-validation** | Splitting data into parts, training on some and testing on the others, rotating so every part gets tested |
| **Degree** | How many co-authors a person has |
| **Edge** | A line between two dots; here, "wrote a paper together" |
| **Embedding (node embedding)** | A list of numbers (a "position") for each person |
| **Ground truth** | The real answer, used for grading |
| **k-core** | What's left after repeatedly removing everyone with fewer than k connections |
| **k-Means** | A method that sorts points into k groups around k centre points |
| **Logistic regression** | One of the simplest classifiers; it draws straight dividing lines between groups |
| **Macro-F1** | A score averaged over groups, so small groups count as much as big ones |
| **Main piece (giant component, LCC)** | The biggest connected piece of the network |
| **Majority vote** | Naming a group after the venue most of its members belong to |
| **Negative sampling** | A training shortcut: learn to tell real pairs from random fake ones |
| **Neighbour agreement** | The share of your co-authors who have the same venue label as you |
| **Neighbour vote** | Guessing your venue as the most common known venue among your co-authors |
| **NMI** | Score for how much our groups tell you about the real venues. 0 = nothing, 1 = everything |
| **Node** | A dot; here, a person |
| **Orphan venue** | A venue that ended up with no group named after it |
| **p and q** | Node2Vec's two walking dials: going back (p) and exploring far vs staying near (q) |
| **p-value** | Roughly, the chance of seeing a result this strong if nothing real were going on |
| **Random walk** | A path made by hopping to a random neighbour again and again |
| **Seed** | A number that fixes the random choices so a run can be repeated |
| **Skip-gram** | Word2Vec's guessing game: from one word (or person), guess the ones around it |
| **Spearman ρ (rho)** | How strongly two things rise and fall together, from −1 to +1 |
| **Spectral clustering** | An older maths-based way to split a network by cutting as few lines as possible |
| **t-SNE** | A way to flatten many dimensions into a 2D picture, for looking only |
| **Venue** | A conference or journal. In this guide, short for "venue-based ground-truth community" |
| **Word2Vec** | A method that gives words (here, people) number-positions based on what appears near them |

---

## Appendix C. References

The main sources for the methods and the data.

- **DeepWalk:** Perozzi, Al-Rfou & Skiena (2014), *DeepWalk: Online Learning of Social Representations*, KDD.
- **Node2Vec:** Grover & Leskovec (2016), *node2vec: Scalable Feature Learning for Networks*, KDD.
- **Word2Vec and negative sampling:** Mikolov et al. (2013), *Distributed Representations of Words and Phrases and their Compositionality*, NeurIPS; and *Efficient Estimation of Word Representations in Vector Space* (2013).
- **The dataset, the community definition and the top-5,000 selection:** Yang & Leskovec (2012), *Defining and Evaluating Network Communities based on Ground-truth*, ICDM. SNAP asks you to cite this one.
- **t-SNE:** van der Maaten & Hinton (2008), *Visualizing Data using t-SNE*, JMLR.
- **Spectral clustering:** Ng, Jordan & Weiss (2001), *On Spectral Clustering: Analysis and an Algorithm*, NIPS.
- **Why cheapest cuts find small fringe groups:** Leskovec, Lang, Dasgupta & Mahoney (2009), *Community Structure in Large Networks: Natural Cluster Sizes and the Absence of Large Well-Defined Clusters*, Internet Mathematics.
- **Why simple neighbour-based guessing can beat learned models:** Huang, He, Singh, Lim & Benson (2021), *Combining Label Propagation and Simple Models Out-performs Graph Neural Networks*, ICLR.
- **NMI:** Strehl & Ghosh (2002), *Cluster Ensembles*, JMLR.
- **ARI:** Hubert & Arabie (1985), *Comparing Partitions*, Journal of Classification.
- **k-core:** Seidman (1983), *Network Structure and Minimum Degree*, Social Networks.
- **The first GNN idea:** Gori, Monfardini & Scarselli (2005), *A New Model for Learning in Graph Domains*, IJCNN.
- **Early GNNs:** Scarselli, Gori, Tsoi, Hagenbuchner & Monfardini (2009), *The Graph Neural Network Model*, IEEE Transactions on Neural Networks.
- **GCN:** Kipf & Welling (2017), *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR.
- **GraphSAGE:** Hamilton, Ying & Leskovec (2017), *Inductive Representation Learning on Large Graphs*, NeurIPS.
- **Fast betweenness (the O(people × lines) algorithm networkx uses):** Brandes (2001), *A Faster Algorithm for Betweenness Centrality*, Journal of Mathematical Sociology.
