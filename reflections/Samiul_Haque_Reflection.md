# ENSF 519 Individual Reflection

Samiul Haque | Group 9

## Why I chose this problem

I chose this problem because the ability to identify AI written text from human written text is an important tool as LLMs and other AI tools become more mainstream and easily accessible. While the dataset we used and the problem we aim to solve pertains to identifying reviews for online shopping, similar problems can be addressed such as use of AI for student works or "creative" works. Moreover, the opportunity to build a TextCNN from scratch and see the inner workings of similar tools was an interesting way to connect the course material on neural networks and optimization to a practical problem.

## My contribution

My main responsibilities for this project pertained to handling data preparation and splitting as done in src/data.py, implementing the TextCNN as done in src/models.py and ran all of the models to assess individual performance and compare them on my GTX 1660 SUPER (Including AdamW and momentum SGD). Additionally, because I had personal access to a GPU, I would report observations to my group to discuss adjustments that can be made. Relating to the report I drafted the structure and filled in general results accompanied by early analysis based on the final run I observed and also led its final revision. The final revision included details on the padding and near-duplicate audit (src/audit.py, run with python main.py audit).


## Challenges and what I learned

The biggest challenge I faced was pretty late in the process as I had Claude run through the results I was observing to identify any red flags and it pointed out that TextCNN max-pools over every position, including the padding added to make a batch rectangular, so a review's score would change depending on which reviews it was batched with. I ran an audit that re-scored every review on its own with the saved checkpoints and re-tuned the threshold on validation data the same way. About 3% of predictions flipped, and TextCNN's F1 dropped slightly; 94.2 instead of 94.6 in-domain and 90.7 instead of 91.3 held-out. The conclusions held, so we reported the measured effect instead of retraining rather close to the deadline. I learned that a model's output should not depend on how it is batched, and that a measured limitation that could be improved upon and applied in future endeavors is more valuable than a suspected limitation that isn't understood. I also learned about techniques like stratified splitting, near-duplicate checks and FP16 loss scaling, which weren't covered in lectures. Through suggestions Claude made, followed by my own additional research, I employed them in our project. The same goes for ROC-AUC, which we reported alongside F1 because it measures how well a model ranks reviews without depending on the chosen decision threshold.

## Connection to my career

While I'm unsure to what degree I would like to work in a machine learning role as a software engineer I recognize the value it can bring to such roles and other roles. This project helped me solidify habits for related work such as recording the seed, settings and hardware for every run so results can be traced. Additionally versioning trained checkpoints separately from code, because a mismatch between machines nearly cost us the right weights; and testing that a model gives the same prediction for the same input however it is batched or served. It also taught me to be considerate of a variety of tradeoffs when assessing models and model settings as DistilBERT was more accurate but about 100 times slower to run than TextCNN.
