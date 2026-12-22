SGD-Imbalanced-Classes
Implementation and comparison of weighted and unweighted Stochastic Gradient Descent for imbalanced binary classification using NumPy

Overview
This project investigates the effect of balanced sampling and class weighting on Stochastic Gradient Descent (SGD) for an imbalanced binary classification problem.

The implementation uses Python and NumPy to compare weighted and unweighted SGD with logistic regression.

Objectives
Derive the expected gradient under balanced sampling.
Determine appropriate class weights for recovering the original empirical objective.
Implement SGD using NumPy.
Compare weighted and unweighted SGD on an imbalanced dataset.

Dataset
A synthetic binary classification dataset containing 1,000 observations was generated:
900 negative observations (class -1).
100 positive observations (class +1).

-Negative features sampled from a normal distribution with mean -1 and standard deviation 1.
-Positive features sampled from a normal distribution with mean 1 and standard deviation 1.

Methodology

The logistic regression model uses the following loss function:

[
f_i(w,b)=\log(1+\exp(-y_i(wx_i+b))).
]

Two experiments were conducted using the same balanced sampling sequence:
Unweighted SGD: Both classes use a weight of 1.
Weighted SGD: Class weights are calculated using the class proportions:

[
c_+=2\pi,\qquad c_-=2(1-\pi).
]

Both experiments use 20,000 iterations, a learning rate of 0.05, and averaged parameter estimates.

Tools and Technologies
Python
NumPy
Matplotlib
Google Colab
Jupyter Notebook

Results
The notebook reports the averaged model parameters and mean logistic loss for both experiments. It also provides a graphical comparison of their performance on the original imbalanced dataset.

Repository Contents

SGD_Imbalanced_Classes.ipynb — Complete implementation, mathematical derivations, experiments, results, and discussion.

Author

Goriola-Obafemi Babatunde Sukanmi

M.Sc., Applied Mathematics and Informatics
