# 20262R0136DATA30400 : BIG DATA FINAL PROJECT

The goal through this project is to retrieve the product (10 most probable) given a query.

We will use different method to do so : 
    1. BM25
    2. Bi-Encoder 
    3. Multi-stage : List Fusion BM25 + Bi-Encoder (TOP 200) then Cross-Encoding (TOP 10)
    4. Multi-stage : List Fusion BM25 + Bi-Encoder (TOP 200) then Late Interaction (TOP 10)
    5. Multi-stage : List Fusion BM25 + Bi-Encoder (TOP 200) then Fusion Cross-Encoding (TOP 50) + Late Interaction (TOP 50)  ==> (TOP 10)
    
## BM25 :

Basic bm25 pipeline with the library bm25s, compute 

## Bi-Encoder :

from now on, we will use the open source model "RoBERTa", which is a version of BERT better trained. we have also used "distilBert" for faster computation.

we have finetuned the model through all the query-product_description pairs in the training set which is 80% of the train_gold, we



