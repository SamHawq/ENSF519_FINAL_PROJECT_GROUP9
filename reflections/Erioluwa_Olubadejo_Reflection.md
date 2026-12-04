# ENSF 519 Individual Reflection

Erioluwa Olubadejo | Group 9

## Why I chose this problem

I was interested in this project because it connects to my research on AI-agent security, where I work with automated detections and manually investigate possible false positives. That experience has made me question how much we can trust a tool’s output, even when it looks convincing. With review detection, a wrong prediction could affect a real customer’s review. I wanted to understand where the models worked well, where they struggled, and whether the more complex models offered a meaningful improvement over the TF-IDF baseline.

## My contribution

I worked on the TF-IDF MLP baseline and the error analysis in src/report.py. I compared performance across product categories, review lengths and ratings to get a clearer picture of the mistakes each model was making. I also contributed to and reviewed the Results, Discussion and Conclusion sections of the report.
Part of my work was explaining what the results meant beyond the scores themselves. I helped the group develop our recommendation to MapleMarket, particularly around how the detector could support moderators and where its limitations would require someone to check the prediction.

## Challenges and what I learned

One challenge was explaining why the baseline performed well on familiar categories but dropped more on held-out categories. I worked through the category-level results and the precision and recall values instead of relying only on overall F1. This showed that the baseline missed more generated reviews in unfamiliar categories even when its precision remained high. Looking at short reviews and confident mistakes also helped me connect the numerical results to examples. I learned that error analysis is useful for finding limitations that an average score can hide.

## Connection to software engineering

In software engineering work, I would apply this approach when evaluating a feature before release. I would check which inputs cause failures, explain the limits clearly and use that evidence to guide improvements. For an ML feature, I would also consider the consequences of false positives and false negatives for users. This project made the need for human review clear: a prediction about how a review was written should help a moderator make a decision, and should not automatically decide whether a customer's review is honest.
