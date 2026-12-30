# Dataset attribution

**Dataset:** Sentiment Labelled Sentences, Dimitrios Kotzias (2015), UCI Machine Learning Repository.
**Dataset page:** https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
**DOI:** https://doi.org/10.24432/C57604
**Download:** https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

Research paper: Kotzias, D., Denil, M., de Freitas, N., & Smyth, P. (2015). From Group to Individual Labels Using Deep Features. Proceedings of the 21st ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.

The bundled CSV is a format conversion of the original Amazon cell-product-review subset (`amazon_cells_labelled.txt`). It contains 1,000 English review sentences, with 500 negative and 500 positive labels. Labels originate in the published dataset, not from this implementation. No synthetic reviews were added to training or testing. The other UCI subsets (IMDb and Yelp) are not used.

The cleaning steps are performed by the program: normalize case, HTML, punctuation, spaces, and remove duplicate/conflicting normalized reviews. The four new examples in the program are independently written demonstration sentences, not training data.

Retain this attribution when distributing the data and derived analysis.
