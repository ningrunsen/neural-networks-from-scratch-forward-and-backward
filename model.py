"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    
    
    res = np.zeros_like(x)
    for pos in np.ndindex(x.shape):
        arr1 = x.copy()
        arr2 = x.copy()
        arr1[pos] +=eps
        arr2[pos]-=eps
        grad = (f(arr1)-f(arr2))/(2*eps)
        res[pos]=grad

    return res

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    
    error = np.abs(analytic_grad-numeric_grad)/(np.maximum(np.maximum(analytic_grad,numeric_grad),tol))

    return np.max(error)

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
   
    
  

    w,b  = weight_init_fn(in_dim,out_dim)
    params = {
      'W':w,
      'b':b
    }
    def forward(x):
      w = params['W']
      b = params['b']
      y = x @ w + b

      return (y,x)
    
    def backward(dout,cache):

      dx = dout @ w.T
      dw = cache.T @ dout
      db = np.sum(dout,axis=0)
      grads={
        'W':dw,
        'b':db
      }
      return dx,grads
    return {
      'params':params,
      'forward':forward,
      'backward':backward
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    

    def forward(x):
      return (np.where(x>0,x,0),x)

    def backward(dout, cache):
        dx = dout *(cache>0)

        return dx,{}


    return {
      'forward':forward,
      'backward':backward,
      'params':{}

    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    if scheme=='he':

      s = np.sqrt(6/in_dim)
    elif scheme == 'xavier':
      s = np.sqrt(6/(in_dim+out_dim))
    else:
      raise ValueError
   
    w = np.random.uniform(-s,s,(in_dim,out_dim))
    b = np.zeros(out_dim) 

    return (w,b)

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    
    def loss_fn(logits,labels):
      y_onehot = np.zeros_like(logits)
      y_onehot[np.arange(y_onehot.shape[0]),labels]=1
      logits = logits - np.max(logits,axis=1,keepdims=True)
      b = np.exp(logits)
      s=np.sum(b,axis=1,keepdims=True)
      p = b/s

      log_p = logits - np.log(s)
      loss = -np.sum(log_p*y_onehot,axis=1,keepdims=True)
      loss = np.mean(loss)

      d_logits = (p-y_onehot)/logits.shape[0]

      return loss, d_logits

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    n = len(layers)

    def forward(x):

      fn = [layer['forward'] for layer in layers]

      caches =[]
      y=None
      for f in fn:
        x,cache=f(x)
        caches.append(cache)
    

      return (x,caches)

    def backward(dout, caches):
       
        grads_list = [None]*n
        for i in reversed(range(n)):

          dout,grad = layers[i]['backward'](dout,caches[i])

          grads_list[i]=grad

        return dout,grads_list
    
    return {
      'forward':forward,
      'backward':backward,
      'params':[layer['params'] for layer in layers]
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    
    logits, caches = model['forward'](x)
    loss,d_logits = loss_fn(logits,y)
    dx , param_grads = model['backward'](d_logits,caches)

    return loss,param_grads

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    
    if kind =='sgd':


      def update(p,g):
        if isinstance(p,(tuple,list)):
          for pi,gi in zip(p,g):
            update(pi,gi)
        elif isinstance(p,dict):
          for key in p:
            update(p[key],g[key])
        else:
          p-=lr*g



      def step(grads):
        update(params,grads)

        return params
    

    return {
      'step': step
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    
    logits,caches = model['forward'](x_batch)
    loss,d_logits = loss_fn(logits,y_batch)
    dx, param_grads = model['backward'](d_logits,caches)
    
    optimizer['step'](param_grads)

    return loss

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    from statistics import mean
    def make_batch(x,y,batch_size,seed):
      np.random.seed(seed)
      idxs = np.random.permutation(x.shape[0])

      for i in range(0,x.shape[0],batch_size):
        batch_idxs = idxs[i:i+batch_size]
        yield x[batch_idxs],y[batch_idxs]
    

  

    history =[]
    for _ in range(epochs):
      batches = make_batch(x,y,batch_size,seed)
      losses = []
      for x_batch,y_batch in batches:
        logits,caches = model['forward'](x_batch)
        loss, d_logits = loss_fn(logits,y_batch)
        losses.append(loss)
        dx, grads = model['backward'](d_logits,caches)
        optimizer['step'](grads)
      history.append(mean(losses))
    
    return history

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

