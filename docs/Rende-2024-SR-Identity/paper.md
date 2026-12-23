https://doi.org/10.1038/s42005-024-01732-4

# A simple linear algebra identity to optimize large-scale neural network quantum states

Check for updates

Riccardo Rende <sup>1,3</sup> , Luciano Loris Viteritti <sup>2,3</sup> , Lorenzo Bardone<sup>1</sup>, Federico Becca<sup>2</sup> & Sebastian Goldt <sup>1</sup>

Neural-network architectures have been increasingly used to represent quantum many-body wave functions. These networks require a large number of variational parameters and are challenging to optimize using traditional methods, as gradient descent. Stochastic reconfiguration (SR) has been effective with a limited number of parameters, but becomes impractical beyond a few thousand parameters. Here, we leverage a simple linear algebra identity to show that SR can be employed even in the deep learning scenario. We demonstrate the effectiveness of our method by optimizing a Deep Transformer architecture with $3 \times 1 0 ^ { 5 }$ parameters, achieving state-of-the-art ground-state energy in the $J _ { 1 } \mathrm { - } J _ { 2 }$ Heisenberg model at $J _ { 2 } / J _ { 1 } = 0 . 5$ on the $1 0 \times 1 0$ square lattice, a challenging benchmark in highly-frustrated magnetism. This work marks a significant step forward in the scalability and efficiency of SR for neural-network quantum states, making them a promising method to investigate unknown quantum phases of matter, where other methods struggle.

Deep learning has become crucial in many research fields, with neural networks being the key to achieve impressive results. Well-known examples include deep convolutional neural networks (CNNs) for image recognition<sup>1,2</sup> and Deep Transformers for language-related tasks<sup>3–5</sup>. The success of deep networks comes from two ingredients: architectures with a large number of parameters (often in the billions), which allow for great flexibility, and training these networks on large amounts of data. However, to successfully train these large models in practice, one needs to navigate the complicated and highly non-convex landscape associated with this extensive parameter space.

The most used methods rely on stochastic gradient descent (SGD), where the gradient ofthe loss function is estimated from a randomly selected subset of the training data. Over the years, variations of traditional SGD, such as Adam<sup>6</sup> or AdamW<sup>7</sup>, have proven highly effective, leading to more accurate results. In the late 1990s, Amari et al.<sup>8,9</sup> suggested to use the knowledge of the geometric structure of the parameter space to adjust the gradient direction for non-convex landscapes, defining the concept of natural gradients. In the same years, Sorella<sup>10,11</sup> proposed a similar method, now known as stochastic reconfiguration (SR), to enhance the optimization of variational functions in quantum many-body systems. Importantly, this latter approach typically outperforms other methods such as SGD or Adam, leading to significantly lower variational energies. The main idea of SR is to exploit information about the curvature of the loss landscape, thus improving the convergence speed in landscapes which are steep in some directions and shallow in others<sup>12</sup>. For physically inspired wave functions (e.g., Jastrow-Slater<sup>13</sup> or Gutzwiller-projected states<sup>14</sup>) the original SR formulation is a highly efficient method since there are few variational parameters, typically from O(10) to O(10<sup>2</sup>).

Over the past few years, neural networks have been extensively used as powerful variational Ansätze for studying interacting spin models<sup>15</sup>, and the number of parameters has increased significantly. Starting with simple restricted Boltzmann machines (RBMs)<sup>15–20</sup>, more complicated architectures as CNNs<sup>21–23</sup> and recurrent neural networks<sup>24–27</sup> have been introduced to handle challenging systems. In particular, Deep CNNs<sup>28–31</sup> have proven to be highly accurate for two-dimensional models, outdoing methods as density-matrix renormalization group (DMRG) approaches 32 and Gutzwiller-projected states<sup>14</sup>. These deep learning models have great performances when the number of parameters is large. However, a significant bottleneck arises when employing the original formulation ofSR for optimization, as it is based on the inversion of a matrix of size P × P, where P denotes the number of parameters. Consequently, this approach becomes computationally infeasible as the parameter count exceeds O(10<sup>4</sup>), primarily due to the constraints imposed by the limited memory capacity of currentgeneration GPUs.

Recently, Chen and Heyl<sup>30</sup> made a step forward in the optimization procedure by introducing an alternative method, dubbed MinSR, to train neural-network quantum states. MinSR does not require inverting the original $P \times P$ matrix but instead a much smaller M × M one, where M is the number ofconfigurations used to estimate the SR matrix. This is convenient in the deep learning setup where P ≫ M. Most importantly, this procedure avoids allocating the $P \times P$ matrix, reducing the memory cost. However, this formulation is obtained by minimizing the Fubini-Study distance with an ad hoc constraint. In this work, we first use a simple relation from linear algebra to show, in a transparent way, that SR can be rewritten exactly in a form which involves inverting a small $M \times M$ matrix (in the case of real-valued wave functions and a $2 M \times 2 M$ matrix for complex-valued ones) and that only a standard regularization ofthe SR matrix is required. Then, we exploit our technique to optimize a Deep Vision Transformer (Deep ViT) model, which has demonstrated exceptional accuracy in describing quantum spin systems in one and two spatial dimensions<sup>33–36</sup>. Using almost $3 \times 1 0 ^ { 5 }$ variational parameters, we are able to achieve state-of-the-art ground-state energy in the most paradigmatic example of quantum many-body spin model, the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on square lattice:

$$
\hat { H } = J _ { 1 } \sum _ { \langle i , j \rangle } \hat { \mathbf { S } } _ { i } \cdot \hat { \mathbf { S } } _ { j } + J _ { 2 } \sum _ { \langle \langle i , j \rangle \rangle } \hat { \mathbf { S } } _ { i } \cdot \hat { \mathbf { S } } _ { j }\tag{ð1Þ}
$$

where $\hat { \bf S } _ { i } = ( S _ { i } ^ { x } , S _ { i } ^ { y } , S _ { i } ^ { z } )$ is the $S = 1 / 2$ spin operator at site i and $J _ { 1 }$ and $J _ { 2 }$ are nearest- and next-nearest-neighbour antiferromagnetic couplings, respectively. Its ground-state properties have been the subject ofmany studies over the years, often with conflicting results<sup>14,32,37</sup>. In particular, several works focused on the highly frustrated regime, which turns out to be challenging for numerical methods<sup>14,16,21–23,28–32,37–42</sup> and for this reason it is widely recognized as the benchmark model for validating new approaches. Here, we will focus on the particularly challenging case with $J _ { 2 } / J _ { 1 } = 0 . 5$ on the 10 × 10 cluster, where the exact solution is not known.

Within variational methods, one of the main difficulties comes from the fact that the sign structure ofthe ground state is not known for $J _ { 2 } / J _ { 1 } > 0 .$ Indeed, the Marshall sign rule<sup>43</sup> gives the correct signs (for every cluster size) only when $J _ { 2 } = 0 .$ However, in order to stabilize the optimizations, many previous works imposed the Marshall sign rule as a first approximation for the sign structure (see Marshall prior in Table 1). By contrast, within the present approach, we do not need to use any prior knowledge of the signs, thus defining a very general and flexible variational Ansatz.

In the following, we first show the alternative SR formulation, then discuss the Deep Transformer architecture, recently introduced by some of $\mathbf { u } \mathbf { s } ^ { 3 3 , 3 4 }$ as a variational state, and finally present the results obtained by combining the two techniques on the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model.

## Results

## Stochastic reconfiguration

Finding the ground state ofa quantum system with the variational principle involves minimizing the variational energy $E _ { \theta } = \langle \Psi _ { \theta } | \hat { H } | \Psi _ { \theta } \rangle \big / \langle \Psi _ { \theta } | \bar { \Psi _ { \theta } } \rangle$ where $| \Psi _ { \theta } \rangle$ is a variational state parametrized through a vector θ of P real -parameters; in case of complex parameters, we can treat their real and imaginary parts separately<sup>44</sup>. For a system of N 1/2-spins, $| \Psi _ { \theta } \rangle$ can be expanded in the computational basis $\begin{array} { r } { | \Psi _ { \theta } \rangle = \sum _ { \{ \sigma \} } \Psi _ { \theta } ( \sigma ) | \sigma \rangle } \end{array}$ , where $\bar { \Psi _ { \theta } ( \sigma ) } = \langle \sigma | \Psi _ { \theta } \rangle$ - Pis a map from spin configurations of the Hilbert space, $\{ | \sigma \rangle = | \sigma _ { 1 } ^ { z } , \sigma _ { 2 } ^ { z } , \cdot \cdot \cdot , \sigma _ { N } ^ { z } \rangle , \sigma _ { i } ^ { z } = \pm 1 \}$ , to complex numbers. In a gradient--based optimization approach, the fundamental ingredient is the evaluation of the gradient of the loss, which in this case is the variational energy, with respect to the parameters $\theta _ { \alpha }$ for $\alpha = 1 , . . . , P .$ This gradient can be expressed as a correlation function 44

$$
F _ { \alpha } = - \frac { \partial E _ { \theta } } { \partial \theta _ { \alpha } } = - 2 \Re \big [ \langle ( \hat { H } - \langle \hat { H } \rangle ) ( \hat { O } _ { \alpha } - \langle \hat { O } _ { \alpha } \rangle ) \rangle \big ] ,\tag{ð2Þ}
$$

which involves the diagonal operator $\hat { O } _ { \alpha }$ defined as $O _ { \alpha } ( \sigma ) = \mathrm { \partial L o g } [ \Psi _ { \theta } ( \sigma ) ] /$ $\partial \theta _ { \alpha }$ . The expectation values $\langle . . . \rangle$ are computed with respect to the variational state. The SR updates<sup>10,20,44</sup> are constructed according to the geometric structure of the landscape:

$$
\delta \pmb { \theta } = \tau \big ( S + \lambda \mathbb { I } _ { P } \big ) ^ { - 1 } \boldsymbol { F } ,\tag{ð3Þ}
$$

where τ is the learning rate and λ is a regularization parameter to ensure the invertibility ofthe S matrix. The matrix S has shape $P \times P$ and it is defined in terms of the $\hat { O } _ { \alpha }$ operators<sup>44</sup>

$$
S _ { \alpha , \beta } = \Re \Big [ \langle ( \hat { O } _ { \alpha } - \langle \hat { O } _ { \alpha } \rangle ) ^ { \dagger } ( \hat { O } _ { \beta } - \langle \hat { O } _ { \beta } \rangle ) \rangle \Big ] .\tag{ð4Þ}
$$

Eq. (3) defines the standard formulation of the SR, which involves the inversion of a $P \times P$ matrix, being the bottleneck of this approach when the number of parameters is larger than O(10<sup>4</sup>). To address this problem, we start reformulating Eq. (3) in a more convenient way. For a given sample of M spin configurations {σ<sub>i</sub>} (sampled according to $| \Psi _ { \theta } ( \sigma ) | ^ { 2 } )$ , the stochastic

Table 1 | Ground-state energy on the 10 × 10 square lattice at $J _ { 2 } / J _ { 1 } = 0 . 5$
<table><tr><td>Energy per site</td><td>Wave function</td><td># parameters</td><td>Marshall prior</td><td>Reference</td><td>Year</td></tr><tr><td>-0.48941(1)</td><td>MLP</td><td>893994</td><td>Not available</td><td>42</td><td>2023</td></tr><tr><td>-0.494757(12)</td><td>CNN</td><td>Not available</td><td>No</td><td>23</td><td>2020</td></tr><tr><td>-0.4947359(1)</td><td>Shallow CNN</td><td>11009</td><td>Not available</td><td>22</td><td>2018</td></tr><tr><td>-0.49516(1)</td><td>Deep CNN</td><td>7676</td><td>Yes</td><td>21</td><td>2019</td></tr><tr><td>-0.495502(1)</td><td>PEPS + Deep CNN</td><td>3531</td><td>No</td><td>41</td><td>2021</td></tr><tr><td>-0.495530</td><td>DMRG</td><td>8192 SU(2) states</td><td>No</td><td>32</td><td>2014</td></tr><tr><td>-0.495627(6)</td><td>aCNN</td><td>6538</td><td>Yes</td><td>40</td><td>2023</td></tr><tr><td>-0.49575(3)</td><td>RBM-fermionic</td><td>2000</td><td>Yes</td><td>16</td><td>2019</td></tr><tr><td>-0.49586(4)</td><td>CNN</td><td>10952</td><td>Yes</td><td>39</td><td>2023</td></tr><tr><td>-0.4968(4)</td><td>RBM (ρ = 1)</td><td>Not available</td><td>Yes</td><td>38</td><td>2022</td></tr><tr><td>-0.49717(1)</td><td>Deep CNN</td><td>106529</td><td>Yes</td><td>29</td><td>2022</td></tr><tr><td>-0.497437(7)</td><td>GCNN</td><td>67548</td><td>No</td><td>28</td><td>2023</td></tr><tr><td>-0.497468(1)</td><td>Deep CNN</td><td>421953</td><td>Yes</td><td>31</td><td>2022</td></tr><tr><td>-0.4975490(2)</td><td>VMC (p=2)</td><td>5</td><td>Yes</td><td>14</td><td>2013</td></tr><tr><td>-0.497627(1)</td><td>Deep CNN</td><td>146320</td><td>Yes</td><td>30</td><td>2023</td></tr><tr><td>-0.497629(1)</td><td>RBM +PP</td><td>13132</td><td>Yes</td><td>37</td><td>2021</td></tr><tr><td>-0.497634(1)</td><td>Deep ViT</td><td>267720</td><td>No</td><td>Present work</td><td>2023</td></tr></table>

estimate of $F _ { \alpha }$ can be obtained as:

$$
\bar { F } _ { \alpha } = - \Re \left[ \frac { 2 } { M } { \sum _ { i = 1 } ^ { M } { [ E _ { L i } - \bar { E } _ { L } ] } ^ { * } } [ O _ { \alpha i } - \bar { O } _ { \alpha } ] \right] .\tag{ð5Þ}
$$

Here, $E _ { L i } = \langle \sigma _ { i } | \hat { H } | \Psi _ { \theta } \rangle / \langle \sigma _ { i } | \Psi _ { \theta } \rangle$ defines the local energy for the configuration $| \sigma _ { i } \rangle$ and $O _ { \alpha i } = O _ { \alpha } ( \sigma _ { i } )$ ; in addition, $\bar { E } _ { L }$ and $\bar { O } _ { \alpha }$ denote sample means. -Throughout this work, we adopt the convention of using latin and greek indices to run over configurations and parameters, respectively. Equivalently, Eq. (4) can be stochastically estimated as

$$
\bar { S } _ { \alpha , \beta } = \Re \Bigg [ \frac { 1 } { M } \sum _ { i = 1 } ^ { M } \left[ O _ { \alpha i } - \bar { O } _ { \alpha } \right] ^ { * } \Big [ O _ { \beta i } - \bar { O } _ { \beta } \Big ] \Bigg ] .\tag{ð6Þ}
$$

To simplify further, we introduce $Y _ { \alpha i } = ( O _ { \alpha i } - \bar { O } _ { \alpha } ) / \sqrt { M }$ and $\varepsilon _ { i } = - 2 [ E _ { L i } - \bar { E } _ { L } ] ^ { * } / \sqrt { M }$ fifififi, allowing us to express Eq. (5) in matrix notation as $\bar { \pmb { F } } = \Re [ Y { \pmb \varepsilon } ]$ fifififiand Eq. (4) as $\bar { \boldsymbol { S } } = \Re [ Y Y ^ { \dag } ]$ . Writing $Y = Y _ { R } + i Y _ { I }$ we obtain:

$$
\bar { \boldsymbol { S } } = Y _ { R } \boldsymbol { Y } _ { R } ^ { T } + Y _ { I } \boldsymbol { Y } _ { I } ^ { T } = \boldsymbol { X } \boldsymbol { X } ^ { T }\tag{ð7Þ}
$$

where $X = \mathrm { C o n c a t } \left( Y _ { R } , Y _ { I } \right) \in \mathbb { R } ^ { P \times 2 M }$ , the concatenation being along the last axis. Furthermore, using $\varepsilon = \varepsilon _ { R } + i \varepsilon _ { I } ,$ the gradient of the energy can be recast as

$$
\bar { \boldsymbol { F } } = Y _ { \boldsymbol { R } } \pmb { \varepsilon } _ { \boldsymbol { R } } - Y _ { \boldsymbol { I } } \pmb { \varepsilon } _ { \boldsymbol { I } } = X \pmb { f } ,\tag{ð8Þ}
$$

with $\pmb { f } = \mathrm { C o n c a t } \left( \pmb { \varepsilon } _ { R } , - \pmb { \varepsilon } _ { I } \right) \in \mathbb { R } ^ { 2 M }$ . Then, the update of the parameters in Eq. (3) can be written as

$$
\delta \pmb { \theta } = \tau ( X X ^ { T } + \lambda \mathbb { I } _ { P } ) ^ { - 1 } X \pmb { f } .\tag{ð9Þ}
$$

This reformulation ofthe SRupdates is a crucial step, which allows the use ofthe well-known push-through identity $( A B + \lambda \mathbb { I } _ { n } ) ^ { - 1 } A = A ( B A + \lambda \mathbb { I } _ { m } ) ^ { - 1 4 5 , 4 6 } ,$ where A and B are respectively matrices with dimensions n × m and m × n (see “Methods” for a derivation). As a result, Eq. (9) can be rewritten as

$$
\pmb { \delta \theta } = \tau X ( X ^ { T } X + \lambda \mathbb { I } _ { 2 M } ) ^ { - 1 } \pmb { f } .\tag{ð10Þ}
$$

This derivation is our first result: it shows, in a simple and transparent way, how to exactly perform the SR with the inversion ofa 2M × 2M matrix and, therefore, without allocating a $P \times P$ matrix. We emphasize that the last formulation is very useful in the typical deep learning setup, where $P \gg M .$ Employing Eq. (10) instead ofEq. (9) proves to be more efficient in terms of both computational complexity and memory usage. The required operations for this new formulation are $O ( M ^ { 2 } P ) + O ( M ^ { 3 } )$ instead of $O ( P ^ { 3 } )$ , and the memory usage is only O(MP) instead ofO(P<sup>2</sup>). For deep neural networks with n layers the memory usage can be further reduced roughly to O(MP/n ) (see ref. 47). We developed a memory-efficient implementation ofSR that is optimized for deployment on a multi-node GPU cluster, ensuring scalability and practicality for real-world applications (see “Methods”). Other methods, based on iterative solvers, require $O ( n M P )$ operations, where n is the number of steps needed to solve the linear problem in Eq. (3). However, this number increases significantly for ill-conditioned matrices (the matrix S has a number of zero eigenvalues equal to $P - M )$ , leading to many non-parallelizable iteration steps and consequently higher computational costs<sup>48</sup>. Our proof also highlights that the diagonal-shift regularization of the S matrix in parameter space [see Eq. (3)] is equivalent to the same diagonal shift in sample space [see Eq. (10)]. Furthermore, it would be interesting to explore the applicability of regularization schemes with parameter-dependent diagonal shifts in the sample space<sup>28,49</sup>. In contrast, for the MinSR update<sup>30</sup>, a pseudo-inverse regularization is applied in order to truncate the effect of vanishing singular values during inversion.

## The variational wave function

The architecture of the variational state employed in this work is based on the Deep ViT introduced and described in detail in ref. 34. In the Deep ViT, the input configuration σ of shape $L \times L$ is initially split into $b \times b$ square patches, which are then linearly projected in a d-dimensional vector space in order to obtain an input sequence of $L ^ { 2 } / b ^ { 2 }$ vectors, i.e., $( \pmb { x } _ { 1 } , \dots , \pmb { x } _ { L ^ { 2 } / b ^ { 2 } } )$ with $\pmb { x } _ { i } \in \mathbb { R } ^ { d } .$ . This sequence is then processed by an encoder block employing Multi-Head Factored Attention (MHFA) mechanism $^ { 3 3 , 5 0 - 5 2 } _ { , }$ . This produces another output sequence ofvectors $( A _ { 1 } , \dots , A _ { L ^ { 2 } / b ^ { 2 } } )$ with $A _ { i } \in \mathbb { R } ^ { \bar { d } }$ and can be formally implemented as follows:

$$
A _ { i , p } = \sum _ { q = 1 } ^ { d } W _ { p , q } \sum _ { j = 1 } ^ { L ^ { 2 } / b ^ { 2 } } \alpha _ { i , j } ^ { \mu ( q ) } \sum _ { r = 1 } ^ { d } V _ { q , r } x _ { j , r } ,\tag{ð11Þ}
$$

where $\mu ( q ) = \lceil q h / d \rceil$ select the correct attention weights of the corresponding head, being h the total number of heads. The matrix $V \in \mathbb { R } ^ { d \times d }$ linearly transforms each input vector identically and independently. Instead, the attention matrices $\alpha ^ { \mu } \in \mathbb { R } ^ { L ^ { 2 } / b ^ { 2 } \times L ^ { 2 } / b ^ { 2 } }$ combine the different input vectors and the linear transformation $W \in \mathbb { R } ^ { d \times d }$ mixes the representations of the different heads.

Due to the global receptive field of the attention mechanism, its computational complexity scales quadraticallywith respect to the length of the input sequence. Note that in the standard dot product self-attention<sup>3</sup>, the attention weights $\alpha _ { i , j }$ are function ofthe inputs, while in the factored case employed here, the attention weights are input-independent variational parameters. This choice is the only custom modification that we employ with respect to the standard Vision Transformer architecture<sup>53</sup>, which is also supported by numerical simulations and analytical arguments suggesting that queries and keys do not improve the performance in these problems<sup>52</sup>. Finally, the resulting vectors $A _ { i }$ are processed by a two layers fully connected network (FFN) with hidden size 2d and ReLu activation function. Skip connections and pre-layer normalization are implemented as described in refs. 34,54. Generally, a total of $n _ { l }$ such blocks are stacked together to obtain a Deep Transformer. This architecture operates on an input sequence, yielding another sequence of vectors $( y _ { 1 } , \ldots , y _ { L ^ { 2 } / b ^ { 2 } } )$ , where each $\boldsymbol { y } _ { i } \in \mathbb { R } ^ { a }$ . At the end, a complex-valued fully connected output layer, with log½coshð Þ as activation function, is applied to $\scriptstyle z = \sum _ { i } y _ { i }$ to produce a single number $\mathrm { L o g } [ \Psi _ { \theta } ( \sigma ) ]$ and predict both the modulus and the phase of the input configuration (refer to Algorithm 1 in “Methods” for a pseudocode of the neural-network architecture).

To enforce translational symmetry, we define the attention weights as $\alpha _ { i , j } ^ { \mu } = \alpha _ { i - j } ^ { \mu } ,$ thereby ensuring translational symmetry among patches. This choice reduces the computational cost during the restoration of the full translational symmetry through quantum number projection<sup>39,55</sup>. Specifically, only a summation involving $\hat { b ^ { 2 } }$ terms is required. Under the specific assumption oftranslationallyinvariant attention weights, the factored attention mechanism can be technically implemented as a convolutional layer with d input channels, d output channels and a very specific choice of the convolutional kernel: $\begin{array} { r } { K _ { \mathfrak { p } , r , k } = \sum _ { q = 1 } ^ { d } W _ { \mathfrak { p } , q } \alpha _ { k } ^ { \mu ( q ) } { \sum _ { r = 1 } ^ { d } } V _ { q , r } \in \mathbb { R } ^ { d \times d \times L ^ { 2 } / b ^ { 2 } } } \end{array}$ . However, it is well-established that weight sharing and low-rank factorizations in learnable tensors within neural networks can lead to significantly different learning dynamics and, consequently, different final solutions<sup>56–58</sup>. Other symmetries of the Hamiltonian in Eq. (1) [rotations, reflections $( C _ { 4 \nu }$ point group) and spin parity] can also be restored within quantum number projection. As a result, the symmetrized wave function reads:

$$
\tilde { \Psi } _ { \boldsymbol { \theta } } ( \sigma ) = \sum _ { i = 0 } ^ { b ^ { 2 } - 1 } \sum _ { j = 0 } ^ { 7 } \Bigl [ \Psi _ { \boldsymbol { \theta } } ( T _ { i } R _ { j } \sigma ) + \Psi _ { \boldsymbol { \theta } } ( - T _ { i } R _ { j } \sigma ) \Bigr ] .\tag{ð12Þ}
$$

In the last equation, $T _ { i }$ and $R _ { j }$ are the translation and the rotation/reflection operators, respectively. Furthermore, due to the SU(2) spin symmetry of the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model, the total magnetization is also conserved and the Monte Carlo sampling (see “Methods”) can be limited in the $S ^ { z } = 0$ sector for the ground-state search.

## Numerical calculations

Our objective is to approximate the ground state of the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model in the highly frustrated point $J _ { 2 } / J _ { 1 } = 0 . 5$ on the $1 0 \times 1 0$ square lattice. We use the formulation ofthe SR in Eq. (10) to optimize a variational wave function parametrized through a Deep ViT, as discussed above. The result in Table 1 is achieved with the symmetrized Deep ViT in Eq. (12) using $b = 2 ,$ $n _ { l } = 8 \mathrm { l a y e r s } ,$ embedding dimension $d = 7 2$ , and h = 12 heads per layer. This variational state has in total 267,720 real parameters (the complex-valued parameters of the output layer are treated as couples of independent realvalued parameters). Regarding the optimization protocol, we choose the learning rate $\tau = 0 . 0 3$ (with cosine decay annealing) and the number of samples is fixed to be M = 6000. We emphasize that using Eq. (9) to optimize this number of parameters would be infeasible on available GPUs: the memory requirement would be more than O(10<sup>3</sup>) gigabytes, one order of magnitude bigger than the highest available memory capacity. Instead, with the formulation ofEq. (10), the memory requirement can be easily handled by available GPUs (see “Methods”). The simulations took 4 days on twenty A100 GPUs. Remarkably, as illustrated in Table 1, we are able to obtain the state-of-the-art ground-state energy using an architecture solely based on neural networks, without using any other regularization than the diagonal shift reported in $\operatorname { E q . }$ (10), fixed to $\lambda = 1 0 ^ { - 4 }$ . We stress that a completely unbiased simulation, without assuming any prior for the sign structure, is performed, in contrast to other cases where the Marshall sign rule is used to stabilize the optimization<sup>21,29–31,37</sup> (see Table 1). Furthermore, we verified with numerical simulations that the final results are not affected by the Marshall prior. This is an important point since a simple sign prior is not available for the majority of the models (e.g., the Heisenberg model on the triangular or Kagome lattices). We would like also to mention that the definition of a suitable architecture is fundamental to take advantage of having a large number ofparameters. Indeed, while a stable simulation with a simple regularization scheme (only defined by a finite value ofλ) is possible within the Deep ViT wave function, other architectures require more sophisticated regularizations. For example, to optimize Deep GCNNs it is necessary to add a temperature-dependent term to the loss function<sup>28</sup> or, for Deep CNNs, a process of variance reduction and reweighting<sup>30</sup> helps in escaping local minima. We also point out that physically inspired wave functions, as the Gutzwiller-projected states<sup>14</sup>, which give a remarkable result with only a few parameters, are not always equally accurate in other cases.

In Fig. 1 we show a typical Deep ViT optimization on the 10 × 10 lattice at $J _ { 2 } / J _ { 1 } = 0 . 5$ . First, we optimize the Transformer having translational invariance among patches (blue curve). Then, starting from the previously optimized parameters, we restore sequentially the full translational invariance (green curve), rotational symmetry (orange curve) and lastly, reflections and spin parity symmetry (red curve). Whenever a new symmetry is restored, the energy reliably decreases<sup>55</sup>. We stress that our optimization process, which combines the SR formulation of Eq. (10) with a real-valued Deep ViT followed by a complex-valued fully connected output layer<sup>34</sup>, is highly stable and insensitive to the initial seed, ensuring consistent results across multiple optimization runs.

## Discussion

We have introduced a formulation of the SR that excels in scenarios where the number of parameters (P) significantly outweighs the number of samples (M) used for stochastic estimations. Exploiting this approach, we attained the state-of-the-art ground-state energy for the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model at $J _ { 2 } / J _ { 1 } = 0 . 5$ , on a 10 × 10 square lattice, optimizing a Deep ViT with $P = 2 6 7 , 7 2 0$ parameters and using only M = 6000 samples. It is essential to note that this achievement highlights the remarkable capability of deep learning in performing exceptionally well even with a limited sample size relative to the overall parameter count. This also challenges the common belief that a large amount of Monte Carlo samples are required to find the solution in the exponentially large Hilbert space and for precise SR optimizations<sup>31</sup>.

![](images/19d0e24115e701b99b3eda395f963781af8d5e048528bcd852888623109be6c7.jpg)  
Fig. 1 | Variational energy optimization. Optimization ofthe Deep ViT with patch size $\begin{array} { r } { b = 2 , n _ { l } = 8 \mathrm { l a y e r s } , } \end{array}$ embedding dimension $d = 7 2$ and $h = 1 2$ heads per layer, on the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model at $J _ { 2 } / J _ { 1 } = 0 . 5$ on the 10 × 10 square lattice. The first 200 optimization steps are not shown for better readability. Inset: first and last 200 optimization steps when recovering sequentially the full translational (green curve), rotational (orange curve), and reflections and parity (red curve) symmetries. The total number ofsteps after restoring the symmetries is 5000 for translations, 5000 for rotations, and 4000 for reflections and parity. The mean energy obtained without quantum number projection is also reported for comparison (blue dashed line).

Our results have important ramifications for investigating the physica properties of challenging quantum many-body problems, where the use of the SR is crucial to obtain accurate results. The use of large-scale neuralnetwork quantum states can open new opportunities in approximating ground states of quantum spin Hamiltonians, where other methods fail. Additionally, making minor modifications to the equations describing parameter updates within the SR framework [see Eq. (10)] enables us to describe the unitary time evolution of quantum many-body systems according to the time-dependent variational principle<sup>44,59,60</sup>. Extending our approach to address time-dependent problems stands as a promising avenue for future works. Furthermore, this formulation of the SR can be a key tool for obtaining accurate results also in quantum chemistry, especially for systems that suffer from the sign problem<sup>61</sup>. Typically, in this case, the standard strategy is to take $M > 1 0 \times P ^ { 4 }$ , which may be unnecessary for deep learning-based approaches.

## Methods

## Linear algebra identity

The key point of the method is the transformation from Eq. (9) to Eq. (10), which uses the matrix identity

$$
( A B + \lambda \mathbb I _ { n } ) ^ { - 1 } A = A ( B A + \lambda \mathbb I _ { m } ) ^ { - 1 } ,\tag{ð13Þ}
$$

where A and B are n × m and m × n matrices, respectively. This identity can be proved starting from

$$
\mathbb { I } _ { m } = ( B A + \lambda \mathbb { I } _ { m } ) ( B A + \lambda \mathbb { I } _ { m } ) ^ { - 1 } ,\tag{ð14Þ}
$$

then, multiplying from the left by A, we get

$$
A = A ( B A + \lambda \mathbb { I } _ { m } ) ( B A + \lambda \mathbb { I } _ { m } ) ^ { - 1 } ,
$$

and exploiting the fact that $A \mathbb { I } _ { m } = \mathbb { I } _ { n } A ,$ we obtain

ð15Þ

$$
A = ( A B + \lambda \mathbb { I } _ { n } ) A ( B A + \lambda \mathbb { I } _ { m } ) ^ { - 1 } .\tag{ð16Þ}
$$

At the end, multiplying from the left by $( A B + \lambda \mathbb { I } _ { n } ) ^ { - 1 }$ , we recover Eq. (13).

Fig. 2 | Message passing interface (MPI) alltoall operation. Graphical representation of MPI alltoall operation to transpose the X matrix distributed across multiple $\mathrm { G P U s } .$ For example, GPU:0 initially contains sub-matrices $A _ { 0 } , A _ { 1 } , A _ { 2 } , A _ { 3 } ,$ , while following the transposition, GPU:0 contains sub-matrices $A _ { 0 } ,$ $B _ { 0 } , C _ { 0 } , D _ { 0 }$

The identity in Eq. (13) is also used in the kernel trick, which is at the basis of kernel methods which have applications in many areas of machine learning<sup>62</sup>, including many-body quantum systems<sup>63</sup>.

## Distributed SR computation

The algorithm proposed in Eq. (10) can be efficiently distributed, both in terms of computational operations and memory, across multiple GPUs. To illustrate this, we consider for simplicity the case of a real-valued wave function, where $\ d X = { \cal Y } _ { R } \equiv { \cal Y } .$ . Given a number M ofconfigurations, they can be distributed across $n _ { G } \mathrm { G P U s } ,$ facilitating parallel simulation of Markov chains. In this way, on the gth GPU, the elements $i \in [ g M / n _ { G } , ( g + 1 ) M / n _ { G } )$ of the vector f are obtained, along with the columns $i \in [ g M / n _ { G } , ( g + 1 )$ $M / n _ { G } )$ of the matrix $X ,$ which we indicate using $X _ { [ : , g ] } .$ To efficiently apply Eq. (10), we employ the message passing interface (MPI) alltoall collective operation to transpose X, yielding the sub-matrix $X _ { [ g , : ] }$ on gth GPU. This sub-matrix comprises the rows elements in $[ g P / n _ { G } , ( g + 1 ) P / n _ { G } )$ of the original matrix X (see Fig. 2). Consequently, we can express:

$$
X ^ { T } X = \sum _ { g = 0 } ^ { n _ { G } - 1 } X _ { [ g , : ] } ^ { T } X _ { [ g , : ] } .\tag{ð17Þ}
$$

The inner products can be computed in parallel on each GPU, while the outer sum is performed using the MPI primitive reduce with the sum operation. The master GPU performs the inversion, computes the vector $t \doteq ( X ^ { T } X + \lambda \mathbb { I } _ { 2 M } ) ^ { - 1 } f$ , and then scatters it across the other GPUs. Finally, after transposing again the matrix X with the MPI alltoall operation, the parameter update can be computed as follows:

$$
\delta \theta = \tau \sum _ { g = 0 } ^ { n _ { G } - 1 } X _ { [ : , g ] } \mathbf { { t } } _ { g } \mathrm { ~ . ~ }\tag{ð18Þ}
$$

This procedure significantly reduces the memory requirement per GPU to $O ( M P / n _ { G } ) ,$ enabling the optimization of an arbitrary number of parameters using the SR approach. In Fig. 3, we report the memory usage and the computational time per optimization step.

## Systematic energy improvement

Here, we discuss the impact ofthe number of samples M and parameters P on the variational energy of the ViT wave function, showing the results in Fig. 4. In the right panel, we show the variational energy as a function of the number of parameters for a fixed number of layers $n _ { l } = 8 ,$ performing the optimizations with M = 6000 samples. The number of parameters is increased by enlarging the width of each layer. In particular, we take the following architectures: $( h = 1 0 , d = 4 0 ) , \ ( h = 1 0 , d = 6 0 ) , \ ( h = 1 2 , d = 7 2 )$ and $( h = 1 4 , d = 1 4 0 )$ with P = 85400, 187100, 267720, and 994,700 parameters, respectively. A similar analysis for a fixed width but varying the number of layers is discussed in ref. 34. Instead, in the left panel, we fix an architecture $( h = 1 2 , d = 7 2 )$ with $n _ { l } = 8$ and increase the number ofsamples M up to 10<sup>4</sup>. Both analyses are performed without restoring the symmetries by quantum number projection; for comparison, we report in the left panel the energy obtained after restoring the symmetries [see Eq. (12)]. The latter one coincides with the ViT wave function used to obtain the energy reported in Table 1. We point out that the energy curves depicted in Fig. 4 are obtained from unbiased simulations, without the utilization ofMarshall sign prior. The final value of the energy, as well as the convergence to it, are qualitatively similar regardless of its inclusion.

<table><tr><td rowspan=2 colspan=1> $\mathbf { A } _ { 0 }$ </td><td rowspan=2 colspan=1> $\mathrm { B } _ { 0 }$ </td><td rowspan=2 colspan=1> $\mathrm { C } _ { 0 }$ </td><td rowspan=2 colspan=1> $\mathrm { D } _ { 0 }$ </td><td></td><td rowspan=1 colspan=1> $\mathbf { A } _ { 0 }$ </td><td rowspan=1 colspan=1> $\mathbf { A } _ { 1 }$ </td><td rowspan=1 colspan=1> $\mathrm { A _ { 2 } }$ </td><td rowspan=1 colspan=1> $\mathrm { A _ { 3 } }$ </td></tr><tr><td></td><td rowspan=2 colspan=1> $\mathrm { B _ { 0 } }$ </td><td rowspan=2 colspan=1> $\mathrm { { B } } _ { 1 }$ </td><td rowspan=2 colspan=1> $\mathrm { { B _ { 2 } } }$ </td><td rowspan=2 colspan=1> $\mathrm { B _ { 3 } }$ </td></tr><tr><td rowspan=3 colspan=1> ${ \bf A } _ { 1 }$ </td><td rowspan=3 colspan=1> $\mathrm { B _ { 1 } }$ </td><td rowspan=3 colspan=1> $\mathrm { C _ { 1 } }$ </td><td rowspan=3 colspan=1> $\mathrm { D } _ { 1 }$ </td><td></td></tr><tr><td></td><td rowspan=1 colspan=1> $\mathrm { C } _ { \mathrm { 0 } }$ </td><td rowspan=1 colspan=1> $\mathrm { C _ { 1 } }$ </td><td rowspan=1 colspan=1> $\mathrm { C _ { 2 } }$ </td><td rowspan=1 colspan=1> $\mathrm { C _ { 3 } }$ </td></tr><tr><td></td><td rowspan=1 colspan=1> $\mathrm { D } _ { 0 }$ </td><td rowspan=1 colspan=1> $\mathbf { D } _ { 1 }$ </td><td rowspan=1 colspan=1> $\mathrm { { D _ { 2 } } }$ </td><td rowspan=1 colspan=1> $\mathrm { D _ { 3 } }$ </td></tr><tr><td rowspan=1 colspan=1> $\mathrm { A _ { 2 } }$ </td><td rowspan=1 colspan=1> $\mathrm { B _ { 2 } }$ </td><td rowspan=1 colspan=1> $\mathrm { C _ { 2 } }$ </td><td rowspan=1 colspan=1> $\mathrm { D _ { 2 } }$ </td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan=1 colspan=1> $\mathrm { A _ { 3 } }$ </td><td rowspan=1 colspan=1> $\mathrm { B _ { 3 } }$ </td><td rowspan=1 colspan=1> $\mathrm { C _ { 3 } }$ </td><td rowspan=1 colspan=1> $\mathrm { { D } _ { 3 } }$ </td><td></td><td></td><td></td><td></td><td></td></tr></table>

![](images/273b62a37ed5cc5d11a94f3aa6fb7e555435df30124130bd389623e08dbdf3fe.jpg)

![](images/b7827ce4e6fb6df75f718d4cd659651570670090faac66a6b464014d137c3014.jpg)  
Fig. 3 | Memory and time usage. Memory usage in gigabytes (a) and computational time per optimization step in seconds (b) as a function of the number of GPUs. The reported values are related to a ViT architecture with $h = 1 2 , d = 7 2 , n _ { l } = 8 ,$ fully symmetrized [see Eq. (12)] and optimized with $M = 6 0 0 0$ samples.

## Details on the Transformer architecture

In this section, we provide a pseudocode (see Algorithm 1) describing the steps for the implementation of the Vision Transformer architecture

![](images/3ea9cceb6215a28bfaad5a289cc32e902fbc656a544dea02c6a7adbd5bc888bb.jpg)

![](images/731758c5258024991e295b31026aee6f5f1eb2bd879708ea1d97a745578a52f7.jpg)  
Fig. 4 | Variational energy scalings. a Energy per site as a function of the number of samples M for a ViT with $n _ { l } = 8$ layers, embedding dimension $d = 7 2$ and $h = 1 2$ heads per layer. b Energy per site as a function of the number of parameters P, increased by adding heads h and taking larger embedding dimensions d, for a fixed number oflayers n = 8. For both panels, the energy values (blue circles) are obtained without restoring the symmetries; for comparison, we also show the energy corresponding to the fully symmetrized state in Eq. (12) (red star) which is the one reported in Table 1.

employed in this work and described in the “Results” section. In particular, we emphasize that skip connections and layer normalization are implemented as described in ref. 54.

## Algorithm 1. Vision Transformer wave function

1: Input configuration $\sigma \in \{ - 1 , 1 \} ^ { L \times L }$   
2: Patch and Embed: $\mathcal { X }  ( \pmb { x } _ { 1 } , \ldots \pmb { x } _ { L ^ { 2 } / b ^ { 2 } } ) \in \mathbb { R } ^ { L ^ { 2 } / b ^ { 2 } \times d }$   
3: for $i = 1 , n _ { l }$ do   
4: $\mathcal { X }  \mathcal { X } + \mathrm { M H F A } ( \mathrm { L a y e r N o r m } ( \mathcal { X } ) )$   
5: $\mathcal { X }  \mathcal { X } + \mathrm { F F N } ( \mathrm { L a y e r N o r m } ( \mathcal { X } ) )$   
6: end for   
7: $( y _ { 1 } , . . . y _ { { \cal L } ^ { 2 } / b ^ { 2 } } )$ LayerNorm ð Þ   
8: $\begin{array} { r } { z  \sum _ { i = 1 } ^ { d } y _ { i } } \end{array}$   
9: $\begin{array} { r } { \log [ \overline { { \Psi _ { \theta } ( \sigma ) } } ] ^ { * }  \sum _ { \alpha = 1 } ^ { d } g ( b _ { \alpha } + \pmb { w } _ { \alpha } \cdot \pmb { z } ) } \end{array}$

## Monte Carlo sampling

The expectation value of an operator $\hat { \boldsymbol A }$ on a given variational state $| \Psi _ { \theta } \rangle$ can be computed as

$$
\langle \hat { A } \rangle = \frac { \langle \Psi _ { \theta } | \hat { A } | \Psi _ { \theta } \rangle } { \langle \Psi _ { \theta } | \Psi _ { \theta } \rangle } = \sum _ { \{ \sigma \} } P _ { \theta } ( \sigma ) A _ { L } ( \sigma ) ,\tag{ð19Þ}
$$

where $P _ { \theta } ( \sigma ) \propto | \Psi _ { \theta } ( \sigma ) | ^ { 2 }$ and $A _ { L } ( \sigma ) = \langle \sigma | \hat { A } | \Psi _ { \theta } \rangle / \langle \sigma | \Psi _ { \theta } \rangle$ is the so-called local estimator of A<sup>^</sup>

$$
A _ { L } ( \sigma ) = \sum _ { \{ \sigma ^ { \prime } \} } \langle \sigma | \hat { A } | \sigma ^ { \prime } \rangle \frac { \Psi _ { \theta } ( \sigma ^ { \prime } ) } { \Psi _ { \theta } ( \sigma ) } .\tag{ð20Þ}
$$

For any local operator $( \mathrm { e . g . }$ the Hamiltonian) the matrix $\langle \sigma \vert \hat { A } \vert \sigma ^ { \prime } \rangle$ is sparse, then the calculation of $A _ { L } ( \sigma )$ is at most polynomial in the number of spins. Furthermore, if it is possible to efficiently generate a sample of configurations $\left\{ \sigma _ { 1 } , \sigma _ { 2 } , . . . , \sigma _ { M } \right\}$ from the distribution $P _ { \theta } ( \sigma )$ (e.g., by performing a Markov chain Monte Carlo), then Eq. (19) can be used to obtain a stochastic estimation of the expectation value

$$
\bar { \boldsymbol { A } } = \frac { 1 } { M } \sum _ { i = 1 } ^ { M } \boldsymbol { A } _ { L } ( \sigma _ { i } ) ,\tag{ð21Þ}
$$

where $\scriptstyle { \bar { A } } \approx \langle { \hat { A } } \rangle$ i and the accuracy ofthe estimation is controlled by a statistical error which scales as $O ( 1 / \sqrt { M } )$ .

Note added to the proof. During the revision process, we became aware of an updated version of Ref. 30 where a variational energy per site of -0.4976921(4) has been obtained.

## Data availability

The data that support the findings of this study are available from the corresponding author upon reasonable request.

## Code availability

The variational quantum Monte Carlo and the Deep ViT architecture were implemented in $\mathrm { J A X ^ { 6 4 } }$ . The parallel implementation of the stochastic reconfiguration was implemented using mpi4jax<sup>65</sup>, and it is available on $\mathrm { N e t K e t ^ { \bar { 4 } 8 } }$ , under the name ofVMC\_SRt. The ViT architecture will be made available from the authors upon reasonable request.

Received: 23 October 2023; Accepted: 3 July 2024; Published online: 02 August 2024

## References

1. Krizhevsky, A., Sutskever, I. & Hinton, G. E. Imagenet classification with deep convolutional neural networks. in Advances in Neural Information Processing Systems Vol. 25 (eds Pereira, F. et al.) (Curran Associates, Inc., 2012). https://proceedings.neurips.cc/paper\_files/ paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf.

2. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. In 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR) 770–778 (IEEE, 2016).

3. Vaswani, A. et al. Attention is all you need. In Advances in Neural Information Processing Systems 30 (Curran Associates, Inc., 2017).

4. Devlin, J., Chang, M.-W., Lee, K. & Toutanova, K. Bert: pre-training of deep bidirectional transformers for language understanding. In Proc. 2019 Conference ofthe NorthAmerican ChapteroftheAssociation for Computational Linguistics: Human Language Technologies (Association for Computational Linguistics, 2019).

5. Brown, T., Mann, B., Ryder, N. et al. Language models are few-shot learners. InAdvances in Neural Information Processing Systems, Vol. 33, 1877–1901 (Curran Associates, Inc., 2020). https://proceedings.neurips. cc/paper\_files/paper/2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf.

6. Kingma, D. P. & Ba, J. Adam: a method for stochastic optimization. In Proc. International Conference on Learning Representations (ICLR) (ICLR, 2017).

7. Loshchilov, I. & Hutter, F. Decoupled weight decay regularization. In Proc. International Conference on Learning Representations (ICLR) (OpenReview.net, 2019).

8. Amari, S. & Douglas, S. Why natural gradient? In Proc. 1998 IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP ’98 (Cat. No. 98CH36181), Vol. 2, 1213–1216 (IEEE, 1998).

9. Amari, S., Karakida, R. & Oizumi, M. Fisher information and natural gradient learning in random deep networks. In Proc. Twenty-Second International Conference on Artificial Intelligence and Statistics, Proceedings of Machine Learning Research (eds. Chaudhuri, K. & Sugiyama, M.) Vol. 8, 9694–702 (PMLR, 2019). https://proceedings. mlr.press/v89/amari19a.html.

10. Sorella, S. Green function Monte Carlo with stochastic reconfiguration. Phys. Rev. Lett. 80, 4558–4561 (1998).

11. Sorella, S. Wave function optimization in the variational Monte Carlo method. Phys. Rev. B 71, 241103 (2005).

12. Park, C. Y. & Kastoryano, M. J. Geometry of learning neural quantum states. Phys. Rev. Res. 2, 023232 (2020).

13. Capello, M., Becca, F., Fabrizio, M., Sorella, S. & Tosatti, E. Variational description of Mott insulators. Phys. Rev. Lett. 94, 026406 (2005).

14. Hu, W.-J., Becca, F., Parola, A. & Sorella, S. Direct evidence for a gapless Z spin liquid by frustrating néel antiferromagnetism. Phys. Rev. B 88, 060402 (2013).

15. Carleo, G. & Troyer, M. Solving the quantum many-body problem with artificial neural networks. Science 355, 602–606 (2017).

16. Ferrari, F., Becca, F. & Carrasquilla, J. Neural Gutzwiller-projected variational wave functions. Phys. Rev. B 100, 125131 (2019).

17. Nomura, Y., Darmawan, A. S., Yamaji, Y. & Imada, M. Restricted Boltzmann machine learning for solving strongly correlated quantum systems. Phys. Rev. B 96, 205152 (2017).

18. Viteritti, L., Ferrari, F. & Becca, F. Accuracy of restricted Boltzmann machines for the one-dimensional $J _ { 1 } \mathrm { - } J _ { 2 }$ Heisenberg model. SciPost Phys. 12, 166 (2022).

19. Park, C.-Y. & Kastoryano, M. J. Expressive power of complex-valued restricted Boltzmann machines for solving nonstoquastic Hamiltonians. Phys. Rev. B 106, 134437 (2022).

20. Nomura, Y. Boltzmann machines and quantum many-body problems. J. Phys. Condens. Matter 36, 073001 (2023).

21. Choo, K., Neupert, T. & Carleo, G. Two-dimensional frustrated $J _ { 1 } { - } J _ { 2 }$ model studied with neural network quantum states. Phys. Rev. B 100, 125124 (2019).

22. Liang, X. et al. Solving frustrated quantum many-particle models with convolutional neural networks. Phys. Rev. B 98, 104426 (2018).

23. Szabó, A. & Castelnovo, C. Neural network wave functions and the sign problem. Phys. Rev. Res. 2, 033075 (2020).

24. Hibat-Allah, M., Ganahl, M., Hayward, L. E., Melko, R. G. & Carrasquilla, J. Recurrent neural network wave functions. Phys. Rev. Res. 2, 023358 (2020).

25. Roth, C. Iterative retraining of quantum spin models using recurrent neural networks. Preprint at https://doi.org/10.48550/arXiv.2003. 06228 (2020).

26. Hibat-Allah, M., Melko, R. G. & Carrasquilla, J. Supplementing recurrent neural network wave functions with symmetry and annealing to improve accuracy. In Fourth Workshop on Machine Learning and the Physical Sciences (NeurIPS, 2022).

27. Hibat-Allah, M., Melko, R. G. & Carrasquilla, J. Investigating topological order using recurrent neural networks. Phys. Rev. B 108, arXiv:2303.11207 (2023).

28. Roth, C., Szabó, A. & MacDonald, A. H. High-accuracy variational monte carlo for frustrated magnets with deep neural networks. Phys. Rev. B 108, 054410 (2023).

29. Li, M. et al. Bridging the gap between deep learning and frustrated quantum spin system for extreme-scale simulations on new generation of Sunway supercomputer. IEEE Trans. Parallel Distrib. Syst. 33, 2846–2859 (2022).

30. Chen, A. & Heyl, M. Empowering deep neural quantum states through efficient optimization. Nat. Phys. https://doi.org/10.1038/s41567- 024-02566-1 (2023).

31. Liang, X. et al. Deep learning representations for quantum many-body systems on heterogeneous hardware. Mach. Learn.: Sci. Technol. 4, 015035 (2022).

32. Gong, S.-S., Zhu, W., Sheng, D. N., Motrunich, O. I. & Fisher, M. P. A. Plaquette ordered phase and quantum phase diagram in the spin-<sup>1</sup>J –J square Heisenberg model. Phys. Rev. Lett. 113, 027201 (2014).

33. Viteritti, L. L., Rende, R. & Becca, F. Transformer variational wave functions for frustrated quantum spin systems. Phys. Rev. Lett. 130, 236401 (2023).

34. Viteritti, L. L., Rende, R., Parola, A., Goldt, S. & Becca, F. Transformer wave function for the Shastry-Sutherland model: emergence of a spin-liquid phase. Preprint at https://doi.org/10.48550/arXiv.2311. 16889 (2023).

35. Sprague, K. & Czischek, S. Variational Monte Carlo with large patched transformers. Commun. Phys. https://doi.org/10.1038/s42005-024- 01584-y (2023).

36. Luo, D. et al. Gauge-invariant and anyonic-symmetric autoregressive neural network for quantum lattice models. Phys. Rev. Res. 5, 013216 (2023).

37. Nomura, Y. & Imada, M. Dirac-type nodal spin liquid revealed by refined quantum many-body solver using neural-network wave function, correlation ratio, and level spectroscopy. Phys. Rev. X 11, 031034 (2021).

38. Chen, H., Hendry, D., Weinberg, P. &Feiguin, A. Systematic improvement of neural network quantum states using Lanczos. in Advances in Neural Information Processing Systems Vol. 35 (eds. Koyejo, S. et al.) 7490–7503 (Curran Associates, Inc., 2022). https://proceedings.neurips.cc/paper\_ files/paper/2022/file/3173c427cb4ed2d5eaab029c17f221ae-Paper-Conference.pdf.

39. Reh, M., Schmitt, M. & Gärttner, M. Optimizing design choices for neural quantum states. Phys. Rev. B 107, 195115 (2023).

40. Wang, J.-Q., He, R.-Q. & Lu, Z.-Y. Variational optimization of the amplitude of neural-network quantum many-body ground states. Phys. Rev. B 109, 245120 (2023).

41. Liang, X., Dong, S.-J. & He, L. Hybrid convolutional neural network and projected entangled pair states wave functions for quantum many-particle states. Phys. Rev. B 103, 035138 (2021).

42. Ledinauskas, E. & Anisimovas, E. Scalable imaginary time evolution with neural network quantum states. SciPost Phys. 15, 229 (2023)

43. Marshall, W. Antiferromagnetism. Proc. R. Soc. Lond. Ser. A Math. Phys. Sci. 232, 48–68 (1955).

44. Becca, F. & Sorella, S. Quantum Monte Carlo approaches for correlated systems (Cambridge University Press, 2017).

45. Henderson, H. V. & Searle, S. R. On deriving the inverse of a sum of matrices. SIAM Rev. 23, 53–60 (1981).

46. Petersen, K. B. & Pedersen, M. S. The matrix cookbook. http://www2. compute.dtu.dk/pubdb/pubs/3274-full.html (2012).

47. Novak, R., Sohl-Dickstein, J. & Schoenholz, S. S. Fast finite width neural tangent kernel. In Proc. 39th International Conference on Machine Learning, Proceedings of Machine Learning Research Vol. 162, 17018–17044 (PMLR, 2022). https://proceedings.mlr.press/ v162/novak22a.html.

48. Vicentini, F. et al. NetKet 3: machine learning toolbox for many-body quantum systems. SciPost Phys. Codebases. https://doi.org/10. 21468/scipostphyscodeb.7 (2022)

49. Lovato, A., Adams, C., Carleo, G. & Rocco, N. Hidden-nucleons neural-network quantum states for the nuclear many-body problem. Phys. Rev. Res. 4, 043178 (2022).

50. Rende, R., Gerace, F., Laio, A. & Goldt, S. Mapping of attention mechanisms to a generalized Potts model. Phys. Rev. Res. 6, 023057 (2023).

51. Bhattacharya, N. et al. Interpreting potts and transformer protein models through the lens of simplified attention. Pac. Symp. Biocomput. 27, 34–45 (2020).

52. Rende, R. &Viteritti, L. L. Are queries and keys always relevant? A case study on transformer wave functions. Preprint at https://doi.org/10. 48550/arXiv.2405.18874 (2024).

53. Dosovitskiy, A. et al. An image is worth 16x16 words: transformers for image recognition at scale. In Proc. International Conference on Learning Representations (OpenReview.net, 2021).

54. Xiong, R. et al. On layer normalization in the transformer architecture. In Proc. Machine Learning Research (JMLR.org, 2020).

55. Nomura, Y. Helping restricted Boltzmann machines with quantumstate representation by restoring symmetry. J. Phys. Condens. Matter 33, 174003 (2021).

56. Urban, G. et al. Do deep convolutional nets really need to be deep and convolutional? In International Conference on Learning Representations (2017). https://openreview.net/forum?id=r10FA8Kxg.

57. d’Ascoli, S., Sagun, L., Biroli, G. & Bruna, J. Finding the needle in the haystack with convolutions: on the benefits of architectural bias. in AdvancesinNeuralInformationProcessingSystems Vol.32(eds.Wallach, H. et al.) (Curran Associates, Inc., 2019). https://proceedings.neurips.cc/

paper\_files/paper/2019/file/124c3e4ada4a529aa0fedece80bb42ab-Paper.pdf.

58. Ingrosso, A. & Goldt, S. Data-driven emergence of convolutional structure in neural networks. Proc. Natl Acad. Sci. USA 119, e2201854119 (2022).

59. Mendes-Santos, T., Schmitt, M. & Heyl, M. Highly resolved spectral functions of two-dimensional systems with neural quantum states. Phys. Rev. Lett. 131, 046501 (2023).

60. Schmitt, M. & Heyl, M. Quantum many-body dynamics in two dimensions with artificial neural networks. Phys. Rev. Lett. 125, 100503 (2020).

61. Nakano, K. et al. TurboRVB: a many-body toolkit for <i>ab initio</i> electronic simulations by quantum Monte Carlo. J. Chem. Phys. 152 https://doi.org/10.1063/F5.0005037 (2020).

62. Bishop, C. M. Pattern Recognition and Machine Learning (Information Science and Statistics) (Springer-Verlag, Berlin, Heidelberg, 2006).

63. Giuliani, C., Vicentini, F., Rossi, R. & Carleo, G. Learning ground states of gapped quantum Hamiltonians with Kernel methods. Quantum 7, 1096 (2023).

64. Bradbury, J. et al. JAX: composable transformations of Python+ NumPy programs. http://github.com/google/jax (2018).

65. Häfner, D. & Vicentini, F. mpi4jax: Zero-copy mpi communication of jax arrays. J. Open Source Softw. 6, 3419 (2021).

## Acknowledgements

We thank R. Favata for critically reading the manuscript and M. Imada for stimulating us with challenging questions. We also acknowledge G. Carleo, F. Vicentini, Y. Nomura, A. Szabó, J. Carrasquilla, and A. Chen for useful discussions. The variational quantum Monte Carlo and the Deep ViT architecture were implemented in JAX<sup>64</sup>. The parallel implementation of the stochastic reconfiguration was implemented using mpi4jax<sup>65</sup>, and it is available on NetKet<sup>48</sup>, under the name of VMC\_SRt. R.R. and L.L.V. acknowledge the CINECA award under the ISCRA initiative, for the availability of high-performance computing resources and support. S.G. acknowledges co-funding from Next Generation EU, in the context of the National Recovery and Resilience Plan, Investment PE1 – Project FAIR “Future Artificial Intelligence Research”. This resource was co-financed by the Next Generation EU [DM 1555 del 11.10.22].

## Author contributions

R.R., L.L.V., and L.B. devised the algorithm with input from F.B. and S.G. and performed the numerical simulations. R.R., L.L.V., L.B., F.B., and S.G. wrote the manuscript.

## Competing interests

The authors declare no competing interests.

## Additional information

Correspondence and requests for materials should be addressed to Riccardo Rende, Luciano Loris Viteritti or Sebastian Goldt.

Peer review information Communications Physics thanks the anonymous reviewers for their contribution to the peer review of this work.

Reprints and permissions information is available at

http://www.nature.com/reprints

Publisher’s note Springer Nature remains neutral with regard to jurisdictional claims in published maps and institutional affiliations.

Open Access This article is licensed under a Creative Commons Attribution 4.0 International License, which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons licence, and indicate if changes were made. The images or other third party material in this article are included in the article’s Creative Commons licence, unless indicated otherwise in a credit line to the material. If material is not included in the article’s Creative Commons licence and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder. To view a copy of this licence, visit http://creativecommons.org/licenses/by/4.0/.

© The Author(s) 2024