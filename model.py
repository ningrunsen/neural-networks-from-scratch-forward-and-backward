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
    if kind =='adam':
      beta1 =0.9
      beta2 = 0.999
      eps =1e-8
      m={}
      v={}
      t=0
      def update(p,g):
        if isinstance(p,(tuple,list)):
          for pi,gi in zip(p,g):
            update(pi,gi)
        elif isinstance(p,dict):
          for key in p:
            update(p[key],g[key])
        else:
          key=id(p)
          if key not in m:
            m[key] = np.zeros_like(p)
            v[key] =np.zeros_like(p)
          m[key]=beta1*m[key] +(1-beta1)*g
          v[key] =beta2*v[key] +(1-beta2)*g**2

          m_hat = m[key]/(1-beta1**t)
          v_hat = v[key]/(1-beta2**t)

          p-=lr*m_hat/(np.sqrt(v_hat)+eps)

      def step(grads):
        nonlocal t
        t+=1
        update(params,grads)
        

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

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    import numpy as np
    SEED = seed
    EPOCHS = 1000
    BATCH_SIZE = 100
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-1,1, size = (1000,input_dim))
    y = (np.abs(x[:, 0]) > 0.5).astype(int)

    def eval(model,x,y):
      
      logits,_ = model['forward'](x)
      y_pred = logits.argmax(axis=1)
      accuracy = np.sum(y_pred==y)/y.shape[0]

      return {
        'accuracy':accuracy,
        'x':x,
        'y':y
      }
    def train_test_split(x,y,rng,ratio=0.8):
      idxs = rng.permutation(x.shape[0])
      train_end = int(x.shape[0]*ratio)
      train_idxs = idxs[:train_end]
      test_idxs = idxs[train_end:]

      return x[train_idxs],y[train_idxs],x[test_idxs],y[test_idxs]




    x_train,y_train,x_test,y_test = train_test_split(x,y,rng)
    layer_1 = make_dense(input_dim,16,initialize_weights)
    layer_2 = make_activation()
    layer_3 = make_dense(16,32,initialize_weights)
    layer_4 = make_activation()
    layer_5 = make_dense(32,num_classes,initialize_weights)
  

    layers = [layer_1,layer_2,layer_3,layer_4, layer_5]

    model = make_sequential(layers)

    params = model['params']
    loss_fn = make_loss()
    optimizer = make_optimizer(params,lr=0.01,kind='adam')

    history = train(model,loss_fn, optimizer,x_train,y_train,EPOCHS,BATCH_SIZE,SEED)

    metrics = eval(model,x_test,y_test)

    return (model,metrics)

# Step 13 - improve_generalization
def improve_generalization(baseline_model_fn, x_train, y_train,
                           x_val, y_val, seed=0):

    def make_optimizer(params, lr=0.05,
                       weight_decay=0.01, reg=True):

        def update(p, g):
            if isinstance(p, (tuple, list)):
                for pi, gi in zip(p, g):
                    update(pi, gi)

            elif isinstance(p, dict):
                for key in p:
                    update(p[key], g[key])

            else:
                if p.ndim >= 2 and reg:
                    g = g + weight_decay * p

                p -= lr * g

        def step(grads):
            update(params, grads)

        return {'step': step}

    loss_fn = make_loss(kind='cross_entropy')

    # Generalized cross-entropy
    def robust_loss(logits, labels):
        q = 0.7
        n = logits.shape[0]

        logits = logits - np.max(
            logits, axis=1, keepdims=True
        )

        exp_logits = np.exp(logits)

        p = exp_logits / np.sum(
            exp_logits, axis=1, keepdims=True
        )

        p_true = p[np.arange(n), labels]

        loss = np.mean((1 - p_true**q) / q)

        y_onehot = np.zeros_like(p)
        y_onehot[np.arange(n), labels] = 1

        d_logits = (
            p_true[:, None]**q * (p - y_onehot)
        ) / n

        return float(loss), d_logits

    def eval(model, x, y):
        logits, _ = model['forward'](x)
        y_pred = logits.argmax(axis=1)

        return {
            'accuracy': float(np.mean(y_pred == y)),
            'y_pred': y_pred
        }

    # Configuration
    BATCH_SIZE = 10
    MAX_EPOCHS = 300
    PATIENCE = 15
    MIN_DELTA = 1e-5

    # Train the unregularized baseline
    np.random.seed(seed)
    model_unreg = baseline_model_fn()

    optimizer_unreg = make_optimizer(
        model_unreg['params'],
        lr=0.05,
        reg=False
    )

    train(
        model_unreg,
        loss_fn,
        optimizer_unreg,
        x_train,
        y_train,
        epochs=70,
        batch_size=BATCH_SIZE,
        seed=seed
    )

    # Internal validation split for early stopping
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x_train))

    split = int(len(x_train) * 0.8)

    train_idx = indices[:split]
    val_idx = indices[split:]

    x_subtrain = x_train[train_idx]
    y_subtrain = y_train[train_idx]

    x_internal_val = x_train[val_idx]
    y_internal_val = y_train[val_idx]

    # Initialize model for early stopping
    np.random.seed(seed)
    model_reg = baseline_model_fn()

    optimizer_reg = make_optimizer(
        model_reg['params'],
        lr=0.05,
        weight_decay=0.01,
        reg=True
    )

    best_loss = float('inf')
    best_epoch = 1
    wait = 0

    # Early stopping
    for epoch in range(MAX_EPOCHS):

        train(
            model_reg,
            robust_loss,
            optimizer_reg,
            x_subtrain,
            y_subtrain,
            epochs=1,
            batch_size=BATCH_SIZE,
            seed=seed + epoch
        )

        # Monitor internal validation cross-entropy
        logits, _ = model_reg['forward'](
            x_internal_val
        )

        val_loss, _ = loss_fn(
            logits, y_internal_val
        )

        if val_loss < best_loss - MIN_DELTA:
            best_loss = val_loss
            best_epoch = epoch + 1
            wait = 0

        else:
            wait += 1

        if wait >= PATIENCE:
            break

    # Reinitialize and train on all training samples
    np.random.seed(seed)
    model_reg = baseline_model_fn()

    optimizer_reg = make_optimizer(
        model_reg['params'],
        lr=0.05,
        weight_decay=0.01,
        reg=True
    )

    for epoch in range(best_epoch):

        train(
            model_reg,
            robust_loss,
            optimizer_reg,
            x_train,
            y_train,
            epochs=1,
            batch_size=BATCH_SIZE,
            seed=seed + epoch
        )

    # Final evaluation on untouched validation data
    metrics_reg = eval(model_reg, x_val, y_val)
    metrics_unreg = eval(model_unreg, x_val, y_val)

    return {
        'val_accuracy': metrics_reg['accuracy'],
        'baseline_val_accuracy': metrics_unreg['accuracy'],
        'predictions': metrics_reg['y_pred'],
        'model': model_reg
    }

