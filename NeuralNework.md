# pytorch_wrapper.classes.NeuralNetwork

## Introduction

This class is a wrapper for training a (pytorch) neural-network with a very few lines of code.
See [how to train](https://github.com/Jakobhenningjensen/pytorch_wrapper/blob/main/README.md#how-to) for a quick overview

## NeuralNet.train(n_epochs,train_dataloader,val_dataloader=None,val_func=None,optimizer = None,optim_kwargs ={"lr":0.01}, lr_scheduler=None, device=None,loss_func=None,
    n_epoch_print=None):

This is the main-function for training a your neural network

target_col: str
            - name of the column for the training/val-dataset specified. Other columns is assumed to be the plain-text

        n_epoch: int
            - number of epochs

        train_dataloader: pytorch.DataLoader
            - A pytorch.DataLoader of the traning-set. Must return (x,y) pair of a batch_size when iterated over

        val_dataloader: pytorch.DataLoader
            - A pytorch.DataLoader of the validation-set. Must return (x,y) pair of a batch_size when iterated over

        val_func: {call-able,None}. Default: None
            - A callable that calculates a validation measure e.g accuracy, F1, ROC-AUC. Must take (y_score,y_true) with correspoding shapes ([n, c],n) where "n" is number of samples an "c" is number of classes as input
              i.e each row in "y_score" is the score for each class - and return a single float.
              If None, uses the multi-class F1 score with weighted average from sklearn (https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)

        optimizer: {optimizer,None}
            - Optimizer used to update weights. All hyper-parameters such as learning rate etc. should be set already. If None (default) using Adam

        optim_kwargs: dict. Default: {"lr":0.01}
            - arguments for the optimizer

        device: {str,None}
            - Which device used for training. If None (default) use GPU if available, else using CPU

        optimizer: {optimizer,None}
            - Optimizer used to update weights. If None (default) using Adam

        lr_scheduler: tuple(torch.optim.lr_scheduler*,kwargs)
            - A tuple where the first element is the learning-rate scheduler and the second is a dictionary containing the arguments to the scheduler
              e.g   lr_scheduler = (torch.optim.lr_scheduler.StepLR, {"step_size":30,"gamma":0.1})

        loss_func: {call-able,None}. Default: None
            - Callable that serves as loss-function when training. If None (default) it uses cross-entropy (https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
              If a function is provided the function must take two inputs ('pred', 'target') and return a score and be differentiable with PyTorch, where pred is of size (n,k)
              and "target" is of size "n" where "n" is number of data and "k" is number of features.

        n_epoch_print: {int,None}
            - Training progress and data is printed after each n_epoch_print i.e if n_epoch_print=5 then after 5,10,15 ... epochs the training-loss (and validtaion-loss if any) is printed


        return
        -------

        train_info:
            - Dictionary with the training-loss (and validtaion-loss if validation set is present)
                - train_loss: array of all loss i.e the avg. batch-loss for each iteration
                - val_loss: array of validtaion loss i.e the avg. batch-loss for each epoch (only if val_dataloader is parsed)
                - val_score: array of validation score (only if val_dataloader is parsed)
