However we can implement a ELBO maximization with a gradient descent algorithm without horizontal space projection.
The problem is that the gradient of the ELBO with respect to the parameters is too large and keeps exploding. So there is no stopping criterion.

How to reproduce:

```
python bayesian_logistic_nw.py --dataset breast_cancer --epochs 8000 --batch_size 50 --beta 1.5e-4 --skip_horizontal_space_projection
```

The gradient of the ELBO with respect to the parameters is too large and keeps exploding. So there is no stopping criterion.

However with horizontal space projection, the gradient is much smaller and the ELBO maximization works fine:

```
python bayesian_logistic_nw.py --dataset breast_cancer --epochs 8000 --batch_size 50 --beta 1.5e-4
```







