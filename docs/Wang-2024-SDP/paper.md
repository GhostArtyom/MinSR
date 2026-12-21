# Certifying Ground-State Properties of Many-Body Systems

Jie Wang ,<sup>1</sup> Jacopo Surace,<sup>2,3</sup> Ir´en´ee Fr´erot ,<sup>4,5</sup> Benoît Legat,<sup>6</sup> Marc-Olivier Renou,<sup>7,8</sup> Victor Magron ,<sup>9</sup> and Antonio Acín<sup>2,10</sup>

<sup>1</sup>Academy of Mathematics and Systems Science, Chinese Academy of Sciences, Beijing, China   
<sup>2</sup>ICFO-Institut de Ciencies Fotoniques, The Barcelona Institute of Science and Technology, Av. Carl Friedrich Gauss 3, 08860 Castelldefels (Barcelona), Spain <sup>3</sup>Perimeter Institute for Theoretical Physics, 31 Caroline Street North, Waterloo, Ontario N2L 2Y5, Canada

<sup>4</sup>Univ. Grenoble Alpes, CNRS, Grenoble INP, Institut N´eel, 38000 Grenoble, France <sup>5</sup>Laboratoire Kastler Brossel, Sorbonne Universit´e, CNRS, ENS-PSL Research University, Coll\`ege de France, 4 Place Jussieu, 75005 Paris, France 6ESAT KUJ

<sup>7</sup>Inria Paris-Saclay, Bâtiment Alan Turing, 1, rue Honor´e d’Estienne d’Orves—91120 Palaiseau, France   
<sup>8</sup>CPHT, Ecole polytechnique, Institut Polytechnique de Paris, Route de Saclay—91128 Palaiseau, France <sup>9</sup>LAAS-CNRS and Institute of Mathematics from Toulouse, Toulouse, France <sup>10</sup>ICREA-Institució Catalana de Recerca i Estudis Avançats, 08010 Barcelona, Spain

0 (Received 2 November 2023; accepted 9 May 2024; published 11 July 2024)

A ubiquitous problem in quantum physics is to understand the ground-state properties of many-body systems. Confronted with the fact that exact diagonalization quickly becomes impossible when increasing the system size, variational approaches are typically employed as a scalable alternative: Energy is minimized over a subset of all possible states and then different physical quantities are computed over the solution state. Despite remarkable success, rigorously speaking, all that variational methods offer are upper bounds on the ground-state energy. On the other hand, so-called relaxations of the ground-state problem based on semidefinite programming represent a complementary approach, providing lower bounds to the ground-state energy. However, in their current implementation, neither variational nor relaxation methods offer provable bound on other observables in the ground state beyond the energy. In this work, we show that the combination of the two classes of approaches can be used to derive certifiable bounds on the value of any observable in the ground state, such as correlation functions of arbitrary order, structure factors, or order parameters. We illustrate the power of this approach in paradigmatic examples of 1D and 2D spin-1=2 Heisenberg models. To improve the scalability of the method, we exploit the symmetries and sparsity of the considered systems to reach sizes of hundreds of particles at much higher precision than previous works. Our analysis therefore shows how to obtain certifiable bounds on many-body ground-state properties beyond energy in a scalable way.

DOI: 10.1103/PhysRevX.14.031006

Subject Areas: Condensed Matter Physics, Quantum Physics, Quantum Information

## I. INTRODUCTION

The quantitative description of many-body quantum systems is one of the most important challenges in physics. A standard formulation of the problem consists of N particles each described by a Hilbert space of dimension d with interactions encapsulated by a Hamiltonian H acting on $\mathbb { C } ^ { d ^ { N } }$ . Typical questions of interest are the study of the system Hamiltonian evolution, the computation of the energy spectrum, or the characterization of thermal and ground-state properties. A brute force approach to these problems requires diagonalization of the Hamiltonian, or more generally, dealing with matrices whose dimension, equal to $d ^ { N }$ , grows exponentially with the number of particles. It is therefore intractable beyond small clusters of particles.

Among quantum many-body problems, the study of ground states plays a central role due to its relevance for the understanding of the low-energy phases in the system, and in particular for the study of genuine quantum correlation properties without a classical analog [1]. Formally, a ground state $\left| \psi _ { \mathrm { G S } } \right.$ of a quantum Hamiltonian H is a state of minimal energy, that is, a minimizer to the following problem:

$$
E _ { \mathrm { G S } } = \operatorname* { m i n } _ { | \psi \rangle \in \mathbb { C } ^ { d ^ { N } } } \langle \psi | H | \psi \rangle .\tag{ð1Þ}
$$

As mentioned, ${ \dot { 1 } } \mathrm { f } \left| \psi \right.$ is decomposed in some given basis of the Hilbert space with an exponentially growing number of parameters, the exact solution to this optimization problem quickly becomes intractable when increasing the system size. In fact, the very enumeration of the exact ground-state coefficients in a given basis is out of reach.

To solve this issue, the standard approach consists of finding approximations to the optimization that provide a much better scaling in terms of computation. By far, the most popular approach is given by variational methods [2]. There, the minimization in Eq. (1) is restricted to a subset of ansatz states A for which the computation of the expectation value $\langle \psi | H | \psi \rangle$ and its minimization is scalable with the number of particles:

$$
E _ { \mathcal { A } } = \operatorname* { m i n } _ { | \psi \rangle \in \mathcal { A } } \langle \psi | H | \psi \rangle .\tag{ð2Þ}
$$

From an optimal solution state $\left| \psi _ { \mathcal { A } } \right.$ , one then computes the value of some physically relevant observables $o _ { \mathcal { A } } = \langle \psi _ { \mathcal { A } } | O | \psi _ { \mathcal { A } } \rangle$ . In these methods, the hope is that the set of ansatz states A is suitably chosen so that the obtained energy and state are close to the unknown exact values, $E _ { \mathcal { A } } \sim E _ { \mathrm { G S } }$ and $| \psi _ { \mathcal { A } } \rangle \sim | \psi _ { \mathrm { G S } } \rangle$ , and so are other physically relevant quantities, $o _ { \mathcal { A } } \sim o _ { \mathrm { G S } } = \langle \psi _ { \mathrm { G S } } | O | \psi _ { \mathrm { G S } } \rangle$

Despite remarkable success, variational methods suffer two major limitations. First, they provide no mathematical guarantee that the derived upper bound $E _ { A }$ is close to the exact ground-state energy $E _ { \mathrm { G S } } .$ , although some physically motivated criteria may be used, for instance, involving the energy variance in the variational state [2]. Second, and more problematically, even with a promise that $E _ { A }$ is close to $E _ { \mathrm { G S } }$ , there is absolutely no guarantee that the state $\left| \psi _ { \mathcal { A } } \right.$ is close to the ground state $\left| \psi _ { \mathrm { G S } } \right.$ (unless one has more information about the system of interest, such as its energy gap). Hence, for observables other than the energy, it is not known how the computed value $o _ { \mathcal { A } }$ relates to the actual ground-state value $o _ { \mathrm { G S } }$ , and in particular, whether $o _ { A }$ represents a lower or upper bound to $o _ { \mathrm { G S } }$ . As it turns out, $o _ { A }$ may significantly differ from $o _ { \mathrm { G S } }$ , as for instance strikingly observed in some fermionic Hubbard models [3]. These issues shall be discussed in more detail in the core of the paper.

Complementary approaches to variational methods, which are the focus of the present work, are so-called relaxations of the ground-state problem. The general idea is to minimize the energy over a set of parameters that contains all the physically possible expectation values $\langle \psi | H | \psi \rangle$ , but also other values that are not allowed by quantum mechanics. As for variational methods, the optimization in the relaxation has a much better scaling than exact diagonalization and can be computed for larger system sizes. An example of this approach is given by the semidefinite programming (SDP) relaxation to noncommutative polynomial optimization problems, which have been considered in many different ground-state problems, see for instance Refs. [4–7], and formalized in Refs. [8,9]; see also Refs. [10,11]. This relaxation, also known as the Navascu´es-Pironio-Acin (NPA) hierarchy, plays a fundamental role in this article and is detailed below. By construction, as the minimization is performed over a set of solutions that contains all the quantum physical values, and also others that do not have a quantum realization, any relaxation provides a lower bound of the exact ground-state energy $E _ { \mathcal { R } } \leq E _ { \mathrm { G S } }$ . Relaxations can also provide estimates $o _ { \mathcal { R } }$ to the expectation value of observables $o$ in the ground state, but in contrast to variational methods, one cannot guarantee that these estimates are compatible with some underlying quantum state. Furthermore, as for variational methods, there is no a priori guarantee that these values are close to those of the ground state, $o _ { \mathcal { R } } \sim o _ { \mathrm { G S } }$ , nor whether they represent upper or lower bounds to the ground-state values. In summary, combining the present techniques, all that can be certified about ground states is that its energy lies within the range $E _ { \mathrm { G S } } \in [ E _ { \mathcal { R } } , E _ { \mathcal { A } } ]$

In this work, we show that the combination of variational methods together with the NPA hierarchy is much richer than previously envisioned, and allows for deriving certified lower and upper bounds, $o _ { \mathrm { L B } }$ and $o _ { \mathrm { U B } } ,$ , on the values of arbitrary observables in the ground state, $\sigma _ { \mathrm { G S } } \in \left[ o _ { \mathrm { L B } } , o _ { \mathrm { U B } } \right]$ We achieve this by assisting the noncommutative polynomial relaxations with some available upper bound of the ground-state energy as given by variational methods, an approach also considered in Ref. [12]. This allows for computing lower and upper bounds to any observable that can be expressed as a polynomial in a family of basic observables. Examples of these operators are correlation functions of arbitrary order, and structure factors which characterize long-range fluctuations in many-body systems. We apply this approach to several paradigmatic spin models. We focus on Heisenberg models with local interactions and translation symmetry in one and two spatial dimensions, and exploit these properties to construct SDP relaxations for systems of up to a hundred particles, obtaining much better bounds to ground-state observables than achieved in previous works. Our approach therefore provides a scalable way to derive provable bounds on ground-state properties, beyond the energy.

The structure of the article is as follows. In Sec. II we introduce the quantum ground-state problem. We review both variational methods and relaxations, with an emphasis on SDP relaxations of noncommutative polynomial optimization because of their central role in our analysis, and see how they provide, respectively, upper and lower bounds to the ground-state energy. In Sec. III we present our main idea and show how to derive certifiable bounds on the ground-state value of any polynomial observable when combining the two approaches. In Sec. IV we provide several applications and illustrations of our construction. We first introduce the general form of the considered models and discuss how to exploit their symmetries and the sparsity of the Hamiltonian to reach systems of hundreds of particles. We then apply the method to different Heisenberg models in one- and two-dimensional lattices. In Sec. V we present several directions for future work to improve the scalability and accuracy of the obtained bounds, and we finally display our conclusions in Sec. VI.

## II. GROUND-STATE PROBLEM

We consider quantum systems composed of N particles, whose interactions are described by a Hamiltonian operator. In what follows, and for simplicity, we are going to focus our discussion on spin systems of finite dimension d on a lattice. The techniques we discuss also apply beyond this scenario, e.g., to fermions or boson models, once one takes into account the respective commutation-type properties of the creation and annihilation operators. We consider systems with local interactions so that it is possible to define a Hamiltonian for an arbitrary number of particles $H _ { N }$ given by a linear combination of different tensor product terms $h _ { i }$ acting on a subset of neighboring particles, $\begin{array} { r } { H _ { N } = \sum _ { i } { a _ { i } h _ { i } } . } \end{array}$ . One is then interested in determining the value $o _ { \mathrm { G S } } ^ { ( N ) }$ of relevant physical observables $O _ { N }$ in the ground state $| \psi _ { \mathrm { G S } } ^ { ( N ) } \rangle$ , see also Eq. (1), namely, $o _ { \mathrm { G S } } ^ { ( N ) } = \langle \psi _ { \mathrm { G S } } ^ { ( N ) } | O _ { N } | \psi _ { \mathrm { G S } } ^ { ( N ) } \rangle$ . Often, one is also interested in the thermodynamic limit of an infinite number of particles, which are typically inferred using scaling considerations by studying the dependence of $o _ { \mathrm { G S } } ^ { ( N ) }$ with N. In what follows, we often remove the dependence on N to simplify the notation.

Exactly solving the ground-state problem is computationally too costly already for systems of several tens of particles, as the Hilbert-space dimension of the systems $( d ^ { N } )$ grows exponentially with the number of particles. Hence, one should abandon looking for an exact solution to the problem and adopt approximations to it, such as variational methods or relaxations, which offer a much more favorable scaling with the number of particles N.

## A. Variational methods

Variational methods restrict the ground-state optimization to a subset of ansatz states A. It is then demanded that the number of parameters needed to specify an ansatz state $| \psi _ { \mathcal { A } } \rangle$ scales polynomially with the number of particles N and that the computation of expectation values of the operators in the Hamiltonian $\langle \psi _ { \mathcal { A } } | h _ { i } | \psi _ { \mathcal { A } } \rangle$ is efficient. This allows for solving the energy minimization over ansatz states, Eq. (2), for systems much larger than those for which an exact diagonalization is possible.

Mean field is one of the simplest instances of a variational method, where the set of ansatz states is defined by product states. Here, the number of parameters scales linearly with the system size Nd, and the mean value of the local terms $h _ { i }$ is easy to compute. The density-matrix renormalization group (DMRG) approach has represented a breakthrough in the design of variational methods, for it often allows one to obtain good approximations to the ground-state energy of gapped 1D systems [13,14]. It is now well understood that the ansatz states relevant in DMRG are the so-called matrix-product states (MPSs), whose description requires $N d \chi ^ { 2 }$ parameters [15–17]. Here $\chi$ is the so-called bond dimension that determines the entanglement properties of the MPS. In fact, product states, used in mean-field calculations, are MPSs of bond dimension $\chi = 1$ . It is known that DMRG works well for 1D systems because ground states of gapped 1D systems with local interactions can be approximated by MPSs of fixed bond dimension; that is, DMRG is optimizing over a set of states that contain a very good approximation to the unknown ground state [18]. Using insights from entanglement theory, it was possible to generalize MPS to other subsets of states, such as projected entangled pair state (PEPS) [19] or multientanglement renormalization ansatz [20–22], which may be viewed as special instances of the more general set of tensor network states [18]. Other popular variational states not based on tensor networks include resonating valence bond states, introduced in the context of quantum magnetism [23], neural network quantum states [24], or correlated plaquette states [25–27].

It is not our purpose to review here all variational methods; instead, we emphasize that despite all their remarkable applications in the study of many-body quantum systems, variational methods do have intrinsic limitations. First of all, for many systems, it is not known whether the actual ground state can be well approximated by a state in the chosen set of ansatz states. For instance, mean-field energy values can easily be computed for very large sizes, but it is expected that ground states of generic Hamiltonians are in fact entangled, so that all entanglement properties—which sometimes form defining properties of the phase as in topological quantum matter [28,29]—are inaccessible by construction. Second, even when ansatz states properly approximate the ground state, the minimization of the energy may remain hard. While an efficient algorithm exists for ground states of 1D gapped local Hamiltonians [30], it is expected that this is an exception. For instance, ground states of 2D gapped systems are known to be well approximated by PEPS, but the computation of expectation values of product operators with PEPS, including even the norm of the state, is #P-hard in the number of tensors defining the state [31]. Third, even if the ground state can be approximated by a given ansatz state and the computation of the energy is scalable, its minimization often presents many local minima and, therefore, one can never guarantee that a good approximation to the ground state has been achieved, $E _ { \mathcal { A } } \sim E _ { \mathrm { G S } }$ . But most importantly, the situation is even worse for other relevant quantities computed from the ansatz state resulting from the minimization, as it is completely unknown how they compare to the actual values in the ground state. In fact, there exist simple paradigmatic models displaying a very complex low-energy landscape, with states very close in energy to the ground state, but with significantly different predictions for other quantities—the fermionic Hubbard model being a prominent example [3].

In summary, variational methods have proven extremely useful to analyze ground-state problems; yet strictly speaking, all that can be certified is an upper bound of the ground-state energy, $E _ { \mathrm { G S } } \leq E _ { \mathcal { A } }$

## B. Relaxations

So-called relaxations of the ground-state problem represent a complementary approach to variational methods. Quite generically, let us consider a given Hilbert space, and a Hamiltonian of the form $\begin{array} { r } { H = \sum _ { i = 1 } ^ { n } a _ { i } h _ { i } } \end{array}$ with $h _ { i }$ some (possibly noncommuting) quantum observables, and $a _ { i }$ some coefficients. One may then consider the following problem: What are the possible combinations of mean values $( \langle h _ { 1 } \rangle , \langle h _ { 2 } \rangle , . . . , \langle h _ { n } \rangle )$ that are allowed by quantum mechanics? The ground-state problem,

$$
E _ { \mathrm { G S } } = \operatorname* { m i n } _ { \{ \langle h _ { i } \rangle \} _ { i } \in \mathcal { M } _ { Q } } \sum _ { i } a _ { i } \langle h _ { i } \rangle ,\tag{ð3Þ}
$$

where

$$
\mathcal { M } _ { Q } = \{ \{ \langle h _ { i } \rangle \} _ { i } \colon \exists | \psi \rangle \mathrm { ~ s u c h ~ t h a t ~ } \forall \mathrm { ~ } i \langle h _ { i } \rangle = \langle \psi | h _ { i } | \psi \rangle \} ,
$$

can then be seen as a special case of this general problem, in which one searches for the minimal value $E _ { \mathrm { G S } }$ of the linear combination $\textstyle \sum _ { i } a _ { i } \langle h _ { i } \rangle$ : Geometrically speaking, one goes as far as possible in the direction $- \vec { a } = - ( a _ { 1 } , . . . , a _ { n } )$ while remaining inside the allowed quantum region for $( \langle h _ { 1 } \rangle , . . . , \langle h _ { n } \rangle )$ [32]. The expectation values $\left. h _ { i } \right.$ are often called moments and, therefore, $\mathcal { M } _ { Q }$ is the set of quantum physical moments. For many-body problems, where the Hilbert space dimension grows exponentially with the system size, the characterization of the set $\mathcal { M } _ { Q }$ is generically very hard. Specifically, it contains as a special case the so-called quantum marginal problem, which is quantum Merlin Arthur hard [33].

In such hard instances, one can however approximate the set $\mathcal { M } _ { Q }$ of physical moments from the outside; this may be achieved, for instance, by deriving independent bounds on the spectra of the operators $h _ { i }$ . This is an example of a socalled relaxation to the problem—one relaxes certain constraints related, e.g., to the noncommutativity of the observables. When performing such a relaxation, one does not include all the constraints that stem from the Hilbert space structure of the problem, and from the algebraic relations between noncommuting observables. One only takes into account a subset of all such constraints. One defines in this way a superset $\mathcal { M } \supseteq \mathcal { M } _ { Q }$ of moments compatible with such relaxed constraints. The set M contains all quantum physical expectation values $\langle h _ { i } \rangle = \langle \psi | h _ { i } | \psi \rangle \in \mathcal { M } _ { Q }$ , but also other values that cannot be written in this form, and therefore do not have a quantum realization.

By construction, when the minimization is performed over the larger set of moments $\mathcal { M } \supseteq \mathcal { M } _ { Q }$ , the obtained energy $E _ { \mathcal { R } }$ cannot be larger than the actual quantum ground-state value; hence, $E _ { \mathcal { R } } \leq E _ { \mathrm { G S } }$

## 1. Simple relaxation: Anderson’s bound

As the concept of relaxation is a central paradigm to this work, let us illustrate some of the above-mentioned basic aspects on a minimal example of three qubits, using a framework initially introduced by Anderson in the condensed matter literature [34]. We consider the Hamiltonian ${ \cal H } = \vec { \sigma } _ { 1 } \cdot \vec { \sigma } _ { 2 } + \vec { \sigma } _ { 2 } \cdot \vec { \sigma } _ { 3 }$ , namely, a so-called Heisenberg model for three qubits, $\vec { \sigma } _ { i } = ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } )$ being the vector of Pauli matrices (Heisenberg models in different geometries will be the focus in Sec. IV). The Hamiltonian H is of the form $H = h _ { 1 } + h _ { 2 }$ , and the operators $h _ { 1 } = \vec { \sigma } _ { 1 } \cdot \vec { \sigma } _ { 2 }$ and $h _ { 2 } = \vec { \sigma } _ { 2 } \cdot \vec { \sigma } _ { 3 }$ do not commute. Anderson’s bound states that $E _ { \mathrm { G S } } \geq$ min $\langle h _ { 1 } \rangle + \operatorname* { m i n } \langle h _ { 2 } \rangle$ , where the min $\left. h _ { i } \right.$ are independently obtained by minimizing over quantum states for two qubits, neglecting the constraints stemming from the appearance of the same operators $\vec { \sigma } _ { 2 }$ in both $h _ { 1 }$ and $h _ { 2 }$ (or equivalently, neglecting the fact that $h _ { 1 }$ and $h _ { 2 }$ do not commute).

Figure 1 shows the range of possible values for $\left( \langle h _ { 1 } \rangle , \langle h _ { 2 } \rangle \right)$ over three-qubit quantum states: the quantum set (in blue), as well as the outer approximation given by Anderson’s relaxation, which amounts to bound $\left. h _ { 1 } \right.$ and $\left. h _ { 2 } \right.$ independently [here, $\vec { \sigma } _ { 1 } \cdot \vec { \sigma } _ { 2 } = 2 \vec { S } _ { \mathrm { t o t } } ^ { 2 } - 3$ with the total spin $\vec { S } _ { \mathrm { t o t } } = ( \vec { \sigma } _ { 1 } + \vec { \sigma } _ { 2 } ) / 2$ , such that $\vec { S } _ { \mathrm { t o t } } ^ { 2 }$ takes its minimal value 0 in the singlet state $( | { \uparrow } { \downarrow } \rangle - | { \downarrow } { \uparrow } \rangle ) / { \sqrt { 2 } }$ , and its maximal value 2 in the triplet states $( | { \uparrow } { \uparrow } \rangle , ( | { \uparrow } { \downarrow } \rangle +$ $| \downarrow \uparrow \rangle / \sqrt { 2 } , | \downarrow \downarrow \rangle ) ;$ ; hence the bounds $- 3 \leq \left. \vec { \sigma } _ { 1 } \cdot \vec { \sigma } _ { 2 } \right. \leq 1$ and similarly for $\langle \vec { \sigma } _ { 2 } \cdot \vec { \sigma } _ { 3 } \rangle ]$ . The Anderson’s bound then gives $E _ { \mathcal { R } } = - 6 \leq \langle H \rangle$ (black dot), a value which is not allowed in quantum mechanics, since there is no threequbit state such that $\langle \vec { \sigma } _ { 1 } \cdot \vec { \sigma } _ { 2 } \rangle = \langle \vec { \sigma } _ { 2 } \cdot \vec { \sigma } _ { 3 } \rangle = - 3$ . In fact, the actual quantum bound is $E _ { \mathrm { G S } } = - 4$ (blue dot). Instead, optimizing over variational states, one would approximate the quantum set from the inside. For instance, in mean field, one mimimizes the energy over product states of the form $\left| \psi \right. = \left| \psi _ { 1 } \right. \otimes \left| \psi _ { 2 } \right. \otimes \left| \psi _ { 3 } \right.$ i, which obey $- 1 \leq \langle \vec { \sigma } _ { i } \cdot \vec { \sigma } _ { j } \rangle \leq 1$ , and therefore one obtains the upper bound $\langle H \rangle _ { \mathrm { m i n } } \leq E _ { \mathcal { A } } = - 2$ (open dot). As expected, one has $E _ { \mathcal { R } } \leq E _ { \mathrm { G S } } \leq E _ { \mathcal { A } }$

![](images/47c973bbe11ca32e9d725c9ecb98e854a2086d71e8f309aefe0c5e8da212f171.jpg)  
FIG. 1. Relaxing the quantum ground-state problem with Anderson’s bound: a three-qubit example (see text).

More generally, in order to obtain the Anderson lower bound to the ground-state energy of a translationally invariant N-particle model, one performs exact diagonalization of the same model but on a smaller size $K < N ,$ with open boundary conditions (OBCs). As the set of moments compatible with an N-particle quantum state is strictly included in the one compatible with a quantum state of $K < N$ particles, it follows that the Anderson bound is a lower bound to the N-particle ground-state energy (see Appendix A for further details).

## 2. Relaxations based on semidefinite programming

Relaxations of polynomial optimization problems based on SDP provide another way to derive lower bounds using a similar argument. Because of the central role they play in our analysis, we first explain the main idea of the construction and then provide more details about its implementation, in particular, in the context of groundstate problems. These relaxations apply to any optimization problem of the form [9]

$$
\begin{array} { r l } { p _ { \operatorname* { m i n } } = \underset { \{ | \psi \rangle , X \} } { \operatorname* { m i n } } } & { \langle \psi | p ( X ) | \psi \rangle } \\ { \mathrm { s u c h ~ t h a t ~ } } & { g _ { j } ( X ) \succeq 0 \quad j = 1 , . . . , m _ { 1 } , } \\ & { \langle \psi | h _ { k } ( X ) | \psi \rangle \geq 0 \quad k = 1 , . . . , m _ { 2 } . } \end{array}\tag{ð4Þ}
$$

Here, $p , g _ { j }$ , and $h _ { k }$ are polynomials defined over a set of n operators $X = ( X _ { 1 } , . . . , X _ { n } ) , \succeq$ refers to operator positivity, and $m _ { 1 }$ and $m _ { 2 }$ denote the number of polynomial constraints of each type in Eq. (4). It is important to mention that the minimization in Eq. (4) is over all possible tuples of operators X satisfying the constraints; that is, it runs over all possible Hilbert spaces in which these operators can be defined. For simplicity in the notation, we restrict the explanation to self-adjoint operators, although all that follows also applies to general operators. The solution to Eq. (4) may be hard. For instance, deciding whether the solution to this optimization problem satisfies either $p _ { \mathrm { m i n } } < 0 ~ \mathrm { o r } ~ p _ { \mathrm { m i n } } > 1$ is Turing undecidable [35].

In Refs. [8,9], it was shown how to construct an infinite hierarchy, known as NPA, of monotonically increasing lower bounds to the solution of the problem, $p ^ { ( 1 ) } \leq p ^ { ( 2 ) } \leq \cdots \leq p ^ { ( \infty ) } \leq p _ { \operatorname* { m i n } }$ . Under some mild assumptions on the operators, that include the situation in which all the operators $X _ { i }$ are bounded, the NPA hierarchy is convergent; that is, $p ^ { ( \infty ) } = p _ { \mathrm { m i n } }$ . The main advantage of the hierarchy is that the computation of each lower bound defines an SDP instance and therefore can efficiently be performed. However, the size of the operators involved in each SDP step of the hierarchy is also monotonically growing and, in the limit, involves operators of infinite size. Interestingly, for some problems, convergence is attained at a finite step in the hierarchy, while for others, first steps of the NPA hierarchy provide a good enough bound of the actual solution.

Because of the generality of the formalism, many ground-state problems can be phrased in the language of polynomial optimization. Fermionic Hamiltonians are often given by polynomials of creation and annihilation operators, which satisfy the anticommutation relations in the form of other polynomials, hence defining an instance of Eq. (4). For spin-1=2 systems, Hamiltonians are defined by polynomials of Pauli matrices on each site. Pauli matrices acting on the same site can be characterized by their algebra while operators on different sites commute, all these constraints having the form of polynomials [see Eq. (8)]. Moreover, for the Pauli algebra, these constraints impose that the solution Hilbert space of Eq. (4) is of finite dimension, in particular, of dimension two. All these ground-state problems define particular instances of the general optimization in Eq. (4) where the polynomial to be minimized is defined by the Hamiltonian, $p ( X ) = H ( X )$ The NPA relaxation therefore provides a rather versatile approach to derive an asymptotically convergent sequence of lower bounds to the ground-state energy of many models of interest, $E ^ { ( 1 ) } \leq E ^ { ( 2 ) } \leq \cdot \cdot \cdot \leq E ^ { ( \infty ) } = E _ { \mathrm { G S } }$ . In fact, as already mentioned, it has already been applied to different models, e.g., in the context of quantum chemistry [4,5], many-body physics [6,7], or conformal bootstrap [36], often before or without awareness of the general mathematical characterization of noncommutative polynomial optimization presented in Refs. [8,9]. As it happens for variational methods, relaxations also provide values for other observables beyond energy $o _ { \mathcal { R } } ,$ but again with no control about whether they are close to or bound in any way the value in the ground state. Therefore, when taken together, all that relaxations and variational methods define is an energy interval in which the searched ground-state energy lies, $E _ { \mathcal { R } } \leq E _ { \mathrm { G S } } \leq E _ { \mathcal { A } }$

Before concluding this part, it is worth mentioning that SDP relaxations of polynomial optimization problems have a long tradition in the context of classical spin systems. In this case, the mathematical framework is the one of commutative polynomial optimization:

$$
\begin{array} { c l l } { { } } & { { p _ { \mathrm { m i n } } = \displaystyle \operatorname* { m i n } _ { x } } } & { { p ( x ) } } \\ { { } } & { { } } \\ { { \mathrm { s u c h \ t h a t } } } & { { g _ { j } ( x ) \ge 0 , \quad j = 1 , . . . , m , } } \end{array}\tag{ð5Þ}
$$

where p and $g _ { j }$ are again polynomials but now over (classical, namely commuting) variables $x = ( x _ { 1 } , . . . , x _ { n } )$ and one deals with standard positivity constraints. Many classical spin systems have the form of polynomials over spin variables $\sigma _ { i }$ such that $\sigma _ { i } ^ { 2 } = 1$ , again a polynomial constraint. A hierarchy of SDP relaxations of commutative polynomial optimization problems was introduced in Ref. [37] and, in fact, the formalism of Ref. [9] used in this work can be understood as the extension of the construction in Ref. [37] to the noncommutative case; see Ref. [9].

## III. CERTIFICATION OF GROUND-STATE PROPERTIES

Variational methods and relaxations of polynomial problems are often seen as two complementary approaches that allow one to bound the ground-state energy from above and below. The main point of our work is to show that their combination is much richer than expected, as together they can be used to derive certifiable bounds on any observable of interest in the ground state.

The idea is quite simple and was also discussed in Ref. [12]. As mentioned above, the ground-state energy problem can be seen as an instance of polynomial optimization because the Hamiltonian can be expressed as polynomials of some operators $X _ { i }$ . For instance, for finite dimensional systems, it is enough to take as $X _ { i }$ a basis for the space of matrices at each site, say Pauli matrices for qubit systems. But in fact, any observable of interest O can be expressed as polynomial on these operators and bounds on it can be derived through the NPA formalism by taking $p ( X ) = O ( X )$ Þ. A direct application of the method would provide rather trivial bounds, because the optimization is not restricted to a region close to the ground state. To enforce this, one can use the best upper bound $E _ { A }$ to the ground-state energy derived through variational methods, as well as the best lower bound $E _ { \mathcal { R } }$ derived through relaxations. This is because these two bounds also have a polynomial form, $\langle \psi | E _ { \mathcal { A } } - H ( X ) | \psi \rangle \geq 0$ and $\langle \psi | H ( X ) -$ $\bar { E _ { \mathcal { R } } } | \psi \rangle \geq 0$ for the upper and lower bounds, and can be added as additional constraints. The resulting optimization reads, cf. Eq. (4),

$$
\begin{array} { r l }  \begin{array} { r l } { \sigma _ { \mathrm { L B } } = \underset { \{ | \psi \} , X \} } & { \langle \psi | O ( X ) | \psi \rangle } \\ { \mathrm { s u c h ~ t h a t ~ } } & { g _ { j } ( X ) \succeq 0 \quad j = 1 , . . . , m _ { 1 } , } \end{array} } \\ { \begin{array} { r l } { \langle \psi | h _ { k } ( X ) | \psi 1 \rangle \geq 0 \quad k = 1 , . . . , m _ { 2 } , } \\ & { \langle \psi | E _ { A } - H ( X ) | \psi \rangle \geq 0 , } \end{array} } \\ & { \langle \psi | H ( X ) - E _ { \mathcal R } | \psi \rangle \geq 0 . } \end{array}\tag{ð6Þ}
$$

The different SDP relaxations of this minimization provide a sequence of lower bounds to the actual value of the observable in the ground state, $o ^ { ( 1 ) } \leq \cdots \leq o ^ { ( \infty ) } \leq o _ { \mathrm { G S } }$ Note that in this case, the asymptotic value $o ^ { ( \infty ) }$ is only guaranteed to be equal to the actual ground-state value $o _ { \mathrm { G S } }$ if $E _ { \mathcal { A } } = E _ { \mathrm { G S } }$ . Finally, upper bounds $o _ { \mathrm { U B } }$ can be derived just by replacing the minimization in Eq. (6) by a maximization, obtaining the announced certifiable bounds for any observable in the ground state, $\sigma _ { \mathrm { G S } } \in \left[ o _ { \mathrm { L B } } , o _ { \mathrm { U B } } \right]$

To illustrate the power of this method, we apply it in what follows to several paradigmatic Heisenberg models for spin-1=2 systems.

## IV. APPLICATIONS AND RESULTS

We present several implementations of the method to obtain certified bounds on ground-state observables for various Heisenberg models in one and two spatial dimensions [38]. Generic Heisenberg models are defined by Hamiltonians of the form

$$
H = ( 1 / 4 ) { \sum _ { i < j } } J _ { i j } \sum _ { a \in \{ x , y , z \} } \sigma _ { i } ^ { a } \sigma _ { j } ^ { a } ,\tag{ð7Þ}
$$

where $i \in \left\{ 1 , 2 , . . . , N \right\}$ label the lattice sites, while the couplings $J _ { i j }$ implicitly define the lattice geometry and $\sigma _ { i } ^ { a }$ are the Pauli matrices acting on site i. The $1 / 4$ prefactor follows standard condensed matter conventions, where Hamiltonians are typically defined in terms of spin operators $s _ { i } ^ { a } = \sigma _ { i } ^ { a } / 2$ instead of Pauli matrices. We shall consider four different geometries.

(1) The Heisenberg model with first-neighbor interactions on a 1D lattice, $J _ { i j } = \delta _ { j , i + 1 }$ , with periodic boundary conditions (PBCs); namely, we use the convention that $N + 1 \equiv 1$ for the $i , j$ labels.

(2) A 1D lattice with first- and second-neighbor couplings, $J _ { i j } = \delta _ { j , i + 1 } + J _ { 2 } \delta _ { j , i + 2 }$ , where the $J _ { 2 }$ term induces geometric frustration.

(3) A 2D square lattice with first-neighbor couplings. Here, lattice sites are labeled by $i = ( x , y )$ with $x , y \in \{ 1 , 2 , . . . , L \}$ (so that $N = L ^ { 2 } )$ , and couplings are of the form $J _ { ( x , y ) , ( x ^ { \prime } , y ^ { \prime } ) } = \delta _ { y ^ { \prime } , y } \delta _ { x ^ { \prime } , x + 1 } +$ $\delta _ { x ^ { \prime } , x } \delta _ { y ^ { \prime } , y + 1 }$ . We take PBCs, namely, $L + 1 \equiv 1$ for both x and y labels.

(4) A 2D square lattice with first- and second-neighbor (frustration-inducing) couplings, where second neighbors are along the diagonal of elementary square plaquettes, namely, extra couplings of the form $J _ { 2 } [ \delta _ { ( x ^ { \prime } , y ^ { \prime } ) , ( x + 1 , y + 1 ) } + \delta _ { ( x ^ { \prime } , y ^ { \prime } ) , ( x + 1 , y - 1 ) } ]$

In all cases, we obtain certified lower bounds on the ground-state energy, as well as upper and lower bounds on relevant observables in the ground state, typically on spin-spin correlation functions.

## A. Algorithmic considerations

We begin with discussing the concrete SDP algorithm tailored to generic Heisenberg models [Eq. (7)]. In particular, we briefly discuss how to reduce the size of SDP relaxations by exploiting algebraic structures of the model, which is crucial in order to obtain the optimal results given some computational resource. More details are given in Appendix B.

The ground-state energy of the Heisenberg model is the optimum of the following noncommutative polynomial optimization problem:

$$
\begin{array} { r l }  \underset { \{ | \psi \} , \sigma _ { i } ^ { \epsilon } \} { \mathrm { m i n } } } & { \langle \psi | H ( \{ \sigma _ { i } ^ { a } \} ) | \psi \rangle } \\ { \mathrm { s u c h ~ t h a t } } & { ( \sigma _ { i } ^ { a } ) ^ { 2 } = 1 , i = 1 , . . . , N ; \quad a \in \{ x , y , z \} , } \\ & { \sigma _ { i } ^ { x } \sigma _ { i } ^ { y } = \mathbf { i } \sigma _ { i } ^ { z } , \quad \sigma _ { i } ^ { y } \sigma _ { i } ^ { x } = - \mathbf { i } \sigma _ { i } ^ { z } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { y } \sigma _ { i } ^ { z } = \mathbf { i } \sigma _ { i } ^ { x } , \quad \sigma _ { i } ^ { z } \sigma _ { i } ^ { y } = - \mathbf { i } \sigma _ { i } ^ { x } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { z } \sigma _ { i } ^ { x } = \mathbf { i } \sigma _ { i } ^ { y } , \quad \sigma _ { i } ^ { x } \sigma _ { i } ^ { z } = - \mathbf { i } \sigma _ { i } ^ { y } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { a } \sigma _ { j } ^ { b } = \sigma _ { j } ^ { b } \sigma _ { i } ^ { a } , \quad 1 \leq i < j \leq N ; \quad a , b \in \{ x , y , z \} . } \end{array}\tag{ð8Þ}
$$

Again, this is because the Hamiltonian can be expressed as a polynomial over the Pauli matrices at each site, $\left\{ \sigma _ { i } ^ { a } \right\} _ { i = 1 , \ldots , N ; a \in \{ x , y , z \} }$ , that is, as a linear combination of some monomials over operators ofthe form $v _ { m } = \sigma _ { i _ { 1 } } ^ { a _ { 1 } } . . . \sigma _ { i _ { p _ { m } } } ^ { a _ { p _ { m } } }$ , where $p _ { m }$ is the degree of the monomial, having $H ( \{ \sigma _ { i } ^ { a } \} ) =$ $\sum _ { m } c _ { m } v _ { m } .$ As explained above, the problem can equivalently be seen as a minimization of the linear function $\langle H \rangle =$ $\textstyle \sum _ { m } c _ { m } \langle v _ { m } \rangle$ over the set of quantum (Pauli) moments $\mathcal { M } _ { Q } = \{ \{ \langle v _ { i } \rangle \} _ { i } \colon \exists | \psi \rangle$ such that $\forall i \langle v _ { i } \rangle = \langle \psi | v _ { i } | \psi \rangle \}$

Without entering into the details, the SDP relaxations of Refs. [8,9] replace the set of quantum moments $\mathcal { M } _ { Q }$ in the optimization by larger moment sets M, hence providing lower bounds of the ground-state energy in Eq. (8). This is achieved by introducing the so-called moment matrices. Specifically, suppose that ${ \boldsymbol { { B } } } = \{ { \boldsymbol { v _ { m } } } \} _ { m }$ is a (Pauli) monomial list. For each quantum realization (namely, for any given quantum state), the quantum moment matrix M indexed by B is defined as $[ \bar { \mathbf { M } } ] _ { v w } = \langle v ^ { \dagger } w \rangle$ . The entries of these quantum moment matrices satisfy a series of linear relations resulting from the constraints in the optimization, in our case coming from the Pauli algebra and the commutation of operators acting at different sites. It is rather easy to see that, for each choice of the monomial list B, the corresponding quantum moment matrix is positive, namely, $\mathbf { M } \succeq 0$ . However, the opposite is not necessarily true: There exist positive moment matrices satisfying the linear relations associated to the constraints that do not have a quantum realization. The different lists of monomials, and corresponding moment matrices, define the different sets of moments M over which the relaxations are built. For that it suffices to consider monomial lists such that the energy can be expressed as a linear combination of the entries of the corresponding moment matrix:

$$
\langle H \rangle = \sum _ { m } c _ { m } u _ { m } = \mathrm { t r } ( H _ { M } \mathbf { M } ) ,\tag{ð9Þ}
$$

for a given matrix $H _ { M }$ depending on the coefficients $c _ { m } ,$ and on the considered relaxation. Then an SDP relaxation to Eq. (8) is given by

$$
\begin{array} { r l } { \underset { \{ \{ \boldsymbol { v } ^ { \dagger } w \} \} _ { v , w \in B } } { \mathrm { m i n } } } & { \mathrm { t r } ( H _ { M } \mathbf { M } ) } \\ { \mathrm { s u c h ~ t h a t } } & { \mathbf { M } \succeq 0 , } \\ & { \mathbf { M } \mathrm { ~ o b e y s ~ s o m e ~ m o m e n t ~ r e p l a c e m e n t ~ r u l e s . } } \end{array}\tag{ð10Þ}
$$

In particular, the equality constraints in Eq. (8) give rise to corresponding replacement rules on monomials, allowing one to reduce them to the normal form $\mathrm { N F } ( u ) \dot { : = } c \sigma _ { i _ { 1 } } ^ { a _ { 1 } } \sigma _ { i _ { 2 } } ^ { a _ { 2 } } \cdot \cdot \cdot \sigma _ { i _ { r } } ^ { a _ { r } }$ with $c \in \{ 1 , - 1 , \mathbf { i } , - \mathbf { i } \} , \ 1 \leq i _ { 1 } <$ $i _ { 2 } < \cdots < i _ { r } \leq N$ . It follows that the moment matrix M satisfies the moment replacement rule: $\langle u \rangle = \langle \mathrm { N F } ( u ) \rangle$ for all entries hui of M. Note that Eq. (10) is a complex SDP. To reformulate Eq. (10) as an SDP over real numbers, we refer the reader to Ref. [39]. It can be seen that the more monomials we include in B, the larger size M has and the tighter lower bound Eq. (10) may provide.

Further symmetry considerations on the concrete considered models allow one to drastically reduce the size of the moment matrix M as well as the number of independent variables involved in Eq. (10). For instance, given the symmetry of Heisenberg models under global rotations of the spins, correlations in the ground state are of the form $( 1 / 4 ) \langle \sigma _ { i } ^ { a } \sigma _ { j } ^ { b } \rangle = \delta _ { a , b } C _ { i j }$ Another relevant symmetry is translation invariance which implies that correlation functions depend only on the relative position of the spins. Details on the technical implementation of those and other symmetries to reduce the computational complexity of the SDP algorithm are given in Appendix B.

## B. Heisenberg chain

The Heisenberg chain is defined by the Hamiltonian

$$
H = ( 1 / 4 ) \sum _ { i = 1 } ^ { N } \sum _ { a \in \{ x , y , z \} } \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } ,\tag{ð11Þ}
$$

![](images/c08a32427456a649304d42fb7490a89bbf43b86f5de4903b85fc02fa5c484b3b.jpg)  
FIG. 2. Ground-state energy per particle in the Heisenberg chain (data in Table II in Appendix C). Upper and lower bounds are derived, respectively, through DMRG and the implemented SDP relaxation. For comparison, we show the expected Anderson bound, that is, the lower bound one would obtain by exactly solving the same system with OBC. This estimation is also computed through DMRG, so that it is possible to plot system sizes that are out of reach for exact diagonalization.

where $N + 1 \equiv 1$ in order to implement PBC. The ground state is critical (namely, gapless in the thermodynamic limit) and displays antiferromagnetic correlations decaying as a power law with distance $\bar { \langle } s _ { i } ^ { a } s _ { i + r } ^ { a } \rangle = ( 1 / 4 ) \langle \sigma _ { i } ^ { a } \sigma _ { i + r } ^ { a } \rangle =$ $C _ { r } \sim ( - 1 ) ^ { r } / r ^ { \alpha }$ with some exponent α [40].

Ground-state energy. The ground-state energy per spin is given by $e _ { \mathrm { P B C } } ( N ) = \langle H \rangle / N = 3 C _ { 1 }$ . In Fig. 2, we plot the best lower bound of $e _ { \mathrm { P B C } }$ as obtained by our SDP relaxation for up to $N = 1 0 0$ spins. As a comparison, we plot the (quasi)exact energy as obtained by DMRG simulations. It is also of interest to compare our SDP lower bound with the Anderson bound, which is obtained by exact diagonalization on a system with open boundary conditions, $\begin{array} { r } { e _ { \mathrm { O B C } } ( K ) \le e _ { \mathrm { P B C } } ( N ) } \end{array}$ for all $N > K$ (see Appendix A for details on the Anderson bound). In Fig. 2, the SDP bound is seen to vastly outperform the Anderson bound (which is in fact estimated with DMRG for the sake of illustration for up to $N = 1 0 0$ , as beyond a few tens of qubits exact diagonalization is out of reach).

To build the moment matrix in the SDP construction, we use all monomials of the form 1, $\sigma _ { i } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } ,$ $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } \sigma _ { i + 3 } ^ { d } ,$ with $i \in \{ 1 , . . . , N \} , j \in \{ 1 , 2 , . . . , r \}$ and $a , b , c , d \in \{ x , y , z \}$ (all different monomials appearing only once). For each size N, we have chosen r as large as possible compatible with memory limitations, namely, $r = \left( N / 2 \right)$ for $\begin{array} { r } { \bar { N } \le 6 0 . } \end{array}$ , and $r = 2 0$ for $N = 8 0 , \ 1 0 0$ Furthermore for $N = 1 0 0$ we discard all degree-four monomials $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } \sigma _ { i + 3 } ^ { d }$ in order to allow for more degree-two monomials. For the sake of completeness, the data plotted in Fig. 2 are also reported in Table II. Combining both the DMRG upper bound $e _ { \mathrm { D M R G } }$ and the SDP lower bound $e _ { \mathrm { S D P } }$ allows us to sandwich the exact ground-state energy with a relative accuracy that remains below $1 0 ^ { - 3 }$ up to $N = 1 0 0$ spins. In contrast, previous works have achieved no better than a few percent accuracy for comparable system sizes [6,7,41]. The small energy gap between the DMRG (variational upper bound) and the SDP (certified lower bound) therefore certifies both the expected good performance of DMRG to approximate the actual 1D ground state and, in turn, also the good performance of the implemented SDP relaxation.

## C. Heisenberg chain with second-neighbor couplings

Our second application is the Heisenberg chain including both first- and second-neighbor couplings, namely, the socalled $J _ { 1 } { - } J _ { 2 }$ Heisenberg model:

$$
H = ( 1 / 4 ) \sum _ { i = 1 } ^ { N } \sum _ { a \in \{ x , y , z \} } [ \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } + J _ { 2 } \sigma _ { i } ^ { a } \sigma _ { i + 2 } ^ { a } ] ,\tag{ð12Þ}
$$

with PBC (in our convention the first-neighbor coupling is $J _ { 1 } = 1 )$ . The $J _ { 2 }$ term induces geometric frustration, leading to the sign problem in quantum Monte Carlo methods and to a richer phase diagram. The model was investigated in early days of DMRG simulations [42], and represents a cornerstone in the study of quantum magnetism, motivating the development of various variational wave functions. In particular, it is predicted that for $J _ { 2 } < J _ { 2 , c } = 0 . 2 4 1 1 6 7 .$ the spin correlation length is infinite, and correlations decay as a power law as in the $J _ { 2 } = 0$ limit [42]. For $J _ { 2 } > J _ { 2 , c } ,$ a gap opens and the system spontaneously forms dimers among first neighbors. In particular, at $J _ { 2 } = 0 . 5$ , the two exact ground states are products of Bell pairs among first neighbors [43]. For larger values of $J _ { 2 }$ , more complex correlation patterns emerge, with both long-range dimerdimer correlations and finite-range spiral spin correlations [42]. Those predictions are based on DMRG (hence, variational) numerical simulations. Here, in contrast, we investigate the ability of SDP techniques to offer relevant lower bounds to the ground-state energy, as well as certified bounds on spin correlations in the ground state—something that, to our knowledge, no other approach can provide. In particular, we certify a change of sign for the secondneighbor spin correlations for $J _ { 2 } > 0 . 5$ (see Fig. 5).

Ground-state energy. In Fig. 3, we plot the best lower bound of the ground-state energy for a system of size $N = 4 0$ , as compared to the DMRG value (the data are reported in Table III; see also Table IV for the lower bounds computed for $N = 1 0 0 )$ . Our compromise for the choice of monomials is different for small and large values of $J _ { 2 }$ . For $J _ { 2 } \leq 1$ , the monomials are the same as for $J _ { 2 } = 0 ;$ namely,

$$
1 , \sigma _ { i } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } \sigma _ { i + 3 } ^ { d } ,
$$

with $i \in \{ 1 , . . . , N \} , j \in \{ 1 , 2 , . . . , r \}$ , and a; $b , c , d \in \{ x , y , z \}$ For $J _ { 2 } > 1$ , to better capture the effect of frustration, our (heuristic yet efficient) choice is

![](images/d64f7e9d64c131afe369f9eb8d0bd543061cecd8af73ef94e08016f9725af4c3.jpg)  
FIG. 3. Ground-state energy per particle in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain $( N = 4 0 ;$ data in Table III). Upper and lower bounds are derived, respectively, through DMRG and the implemented SDP relaxation. Inset: the relative accuracy remains better than 0.016 for all values of $J _ { 2 } .$

$$
1 , \sigma _ { i } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b } , \sigma _ { i } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 4 } ^ { c } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } \sigma _ { i + 3 } ^ { d } ,
$$

with $i \in \{ 1 , . . . , N \} , j \in \{ 1 , 2 , . . . , r \}$ , and $a , b , c , d \in \{ x , y , z \}$

As can be seen in Table III, for $J _ { 2 } \lesssim 0 . 5$ we obtain a relative accuracy of $1 0 ^ { - 3 }$ , and for all values of $J _ { 2 }$ the relative accuracy remains better than $0 . 0 1 6$ . As expected, the largest gap appears at $J _ { 2 } = 1 . 0 $ , where the two couplings become comparable and there is competition between them.

Individual terms in the Hamiltonian. As mentioned, the SDP approach allows one to obtain certified bounds on relevant observables in the ground-state beyond the energy. In order to do so, we constrain the energy to lie in between the DMRG upper bound and the SDP lower bound. As a first application, we compute bounds on the first-neighbor spin correlations $C _ { 1 }$ (see Fig. 4), as well as the secondneighbor spin correlation $C _ { 2 }$ (see Fig. 5), namely, both individual terms composing the Hamiltonian. For the sake of comparison, we also plot the results obtained through DMRG calculations, which are expected to be very close to the exact value. The derived lower and upper bounds certify the following.

![](images/5ea915bdf647c0cf90d8fbb56e2a1543edea65c436c80d049876c8aab9280458.jpg)  
FIG. 4. First-neighbor spin correlations in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain are certified to remain antiferromagnetic $( \langle s _ { 0 } ^ { x } s _ { 1 } ^ { x } \rangle = C _ { 1 } < 0 )$ for all values of $J _ { 2 } ~ ( N = 4 0$ ; data are given in Table V).

(i) First-neighbor correlations remain antiferromagnetic, $C _ { 1 } < 0 .$ , for all values of $J _ { 2 }$ , as its upper bound is always negative (see Fig. 4 and Table V).

(ii) $\mathrm { A t } J _ { 2 } = 0 . 5$ , the second-neighbor correlations change from ferromagnetic $( C _ { 2 } > 0 )$ to antiferromagnetic $( C _ { 2 } < 0 )$ (see Fig. 5 and Table VI). This is a nontrivial qualitative information, illustrating the competition between the $J _ { 1 }$ term which favors staggered correlations among first neighbors (namely, $C _ { 1 } < 0$ and $C _ { 2 } > 0 )$ and the $J _ { 2 }$ term which favors staggered correlations among second neighbours (namely, $C _ { 2 } < 0 )$

These findings are fully compatible with the DMRG results, but recall that the latter cannot provide any certification about these properties. This is our first illustration of how physically relevant correlation properties in the ground state can be certified using SDP relaxations.

Spin correlations. We then study the ability of the SDP approach to bound the spin correlation function at larger distance. In particular, as mentioned, for values of $J _ { 2 } < J _ { 2 , c } :$ , one expects that the system develops antiferromagnetic (that is, staggered) spin correlations which decay as a power law with distance, as in the $J _ { 2 } = 0$ limit [42]. In order to explore the potentiality of SDP relaxations to capture such quasi-long-range order in the ground state, we compute bounds on the spin-spin correlations as a function of distance for a fixed system size of $N = 4 0$ . We consider both $J _ { 2 } = 0 . 2 < J _ { 2 , c }$ (Fig. 6 and Table VII) and $J _ { 2 } = 1 . 0 >$ $J _ { 2 , c } \left( \mathrm { F i g . } \right.$ and Table VIII). As can be seen, the SDP upper and lower bounds tightly sandwich the DMRG value at small distances, while they become looser at larger distances. Yet, one sees the following.

![](images/8f2acab4c5d1a712d8c654af1312f37d3278952470422dfca84572404ae4a93d.jpg)  
FIG. 5. Second-neighbor spin correlations in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain are certified to change from ferromagnetic $( C _ { 2 } > 0 )$ to antiferromagnetic $( C _ { 2 } < 0 )$ when crossing $J _ { 2 } = 0 . 5 \ ( N = 4 0 )$ data are given Table VI).

![](images/fc452fc9dcbd2864d57fd0cff9a64963989c769a9fe9e646967a51a362843cc0.jpg)  
FIG. 6. Spin-spin correlation in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain for $J _ { 2 } = 0 . 2$ and system size $N = 4 0$ (data in Table VII). The staggered sign structure is certified at all distances.

(i) For $J _ { 2 } = 0 . 2 .$ , the SDP bounds are tight enough to certify the staggered sign structure of the correlation function up to the maximal distance $i = N / 2$ (see Fig. 6 and Table VII). Indeed, both the lower and upper bounds change sign with the distance.

(ii) For $J _ { 1 } = 1 . 0 ,$ the SDP bounds certify instead a qualitatively different spatial structure of spin correlations at short distance, while they become much looser at larger distance.

It is important to remark that we have not attempted here to optimize the choice of monomials to best capture the correlation function at large distance; instead we have kept the same monomials as for tightly bounding the energy, which especially constrain correlations at short distances. One can expect to get tighter bounds by tailoring the monomial list to the observable to be certified. We come back to this point below.

![](images/ed810f5e1da14cb887321c9323b6f90c93db380d5d1e7ff6d3b54ac909f450a8.jpg)  
FIG. 7. Spin-spin correlation in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain for $J _ { 2 } = 1 . 0$ and system size $N = 4 0$ (data in Table VIII). Note that the bounds at $i = 1 9$ show a remarkable and surprising improvement. We have, however, verified that the obtained SDP solutions define feasible points and hence provide valid lower and upper bounds.

## D. Square-lattice Heisenberg model

We now move to the most challenging case of two-dimensional systems. As above, we start with the Heisenberg model, but now on a square lattice:

$$
H = ( 1 / 4 ) \sum _ { i = 1 } ^ { L } \sum _ { j = 1 } ^ { L } \sum _ { a \in \{ x , y , z \} } { \sigma _ { ( i , j ) } ^ { a } [ \sigma _ { ( i + 1 , j ) } ^ { a } + \sigma _ { ( i , j + 1 ) } ^ { a } ] } ,\tag{ð13Þ}
$$

where $( i , j )$ label the position of the spins on a square lattice with PBCs $( L + 1 \equiv 1 )$ . In contrast to the 1D model, it is expected that the square-lattice Heisenberg model spontaneously breaks the SU(2) symmetry in the thermodynamic limit and displays true long-range antiferromagnetic order in the ground state. In particular, this implies that $C ( L / 2 , L / 2 ) { \stackrel { \textstyle } { \to } } \operatorname { c s t } > 0$ for $L  \infty ,$ , where we define $C ( i , j ) = ( 1 / 4 ) \langle \sigma _ { ( 0 , 0 ) } ^ { x } \sigma _ { ( i , j ) } ^ { x } \rangle$ . As further discussed below, while we do certify this property for $L \leq 8$ , we cannot reliably extrapolate the obtained SDP bounds to the thermodynamic limit.

Ground-state energy. We first use our SDP algorithm to compute lower bounds on the ground-state energy, as done for the previous models. Our choice of monomials is as follows:

$$
\begin{array} { r l } & { 1 , \sigma _ { ( i , j ) } ^ { a } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + r _ { 1 } , j + r _ { 2 } ) } ^ { b } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i + 1 , j + 1 ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i - 1 , j + 1 ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i + 1 , j + 1 ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i - 1 , j ) } ^ { b } \sigma _ { ( i - 1 , j + 1 ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i + 2 , j ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i , j + 2 ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i , j + 1 ) } ^ { c } \sigma _ { ( i + 1 , j + 1 ) } ^ { d } , } \end{array}
$$

with $i , j \in \{ 1 , 2 , . . . , L \} , \quad r _ { 1 } , r _ { 2 } \in \{ - 3 , - 2 , . . . , 3 \}$ , and $a , b , c , d \in \{ x , y , z \}$ . For $L = 1 0 .$ , we discard all degreefour monomials $\sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i , j + 1 ) } ^ { c } \sigma _ { ( i + 1 , j + 1 ) } ^ { d }$ . We consider systems of linear size $L = 4 , 6 , 8$ , 10.

We compare the derived bounds to the quantum Monte Carlo data from Ref. [44], which are expected to be equal to the exact values (up to statistical error bars which are negligible on the scale of our comparison) (see Fig. 8 and Table IX). The energy gaps are now larger than in the one-dimensional case, but the relative accuracy of the SDP lower bound of the energy is still about 0.01 as compared to the quantum Monte Carlo result.

![](images/561bf9431d0db06443463a13d412350096815b9bd365d09dd65f7143eceed293.jpg)  
FIG. 8. Ground-state energy in the square-lattice Heisenberg model, and comparison to quantum Monte Carlo method (data in Table IX).

![](images/fba662b48bff4fded59abc62c6326ceef4007af87b8aacff31aa1dd4dcef4fd4.jpg)  
FIG. 9. Spin correlation at maximal distance in the squarelattice Heisenberg model as compared to Monte Carlo computations (data in Table X).

Long-range order. We now focus on other ground-state properties beyond energy and, in particular, on long-range correlations. In order to investigate the possibility to certify spontaneous symmetry breaking and the associated longrange antiferromagnetic order in the ground state, we compute bounds on the correlation at maximal distance $C ( L / 2 , L / 2 )$ (see Fig. 9 and Table X). For all the computed sizes, the lower bound on $C ( L / 2 , L / 2 )$ remains positive, hence certifying the presence of long-range order on those sizes. However, similarly to the case of the $J _ { 1 } { - } J _ { 2 }$ model at $J _ { 2 } = 0 . 2$ (Sec. IV C), for increasing system size the SDP bounds on $C ( L / 2 , L / 2 )$ become increasingly looser. It is therefore not possible to argue that $C ( L / 2 , L / 2 )$ will remain positive for $L > 8$ (corresponding to $1 / L < 0 . 1 2 5$ on the figure) from scaling arguments on the derived lower bounds.

Note again that, to derive these bounds on long-range correlations, we have used the same monomial list as for optimizing the ground-state energy. In future works one may instead tailor the choice of the monomials to better bound the correlation function at large distance, which can be expected to offer some improvement.

## E. $J _ { 1 } { \cdot } J _ { 2 }$ square-lattice Heisenberg model

As a last example, we consider the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square lattice:

$$
\begin{array} { r l } & { H = ( 1 / 4 ) \underset { i = 1 } { \overset { L } { \sum } } \underset { j = 1 } { \overset { L } { \sum } } \underset { a \in \{ x , y , z \} } { \sum } \sigma _ { ( i , j ) } ^ { a } [ \sigma _ { ( i + 1 , j ) } ^ { a } + \sigma _ { ( i , j + 1 ) } ^ { a } } \\ & { \quad \quad + J _ { 2 } ( \sigma _ { ( i + 1 , j + 1 ) } ^ { a } + \sigma _ { ( i + 1 , j - 1 ) } ^ { a } ) ] , } \end{array}\tag{ð14Þ}
$$

![](images/9eec0f4abc4b42223ec2775970262090f54c523a164cdc9256832a8fb0d0d671.jpg)  
FIG. 10. Energy lower bounds for the 2D $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square with $L = 1 0$ (data in Table XIII).

with PBC. The $J _ { 2 }$ terms favors antiferromagnetic correlations along the diagonals of the square lattice, which are incompatible with the correlations favored by the firstneighbor $J _ { 1 } = 1$ term and lead to frustration. As for the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain, this model is not amenable to quantum Monte Carlo methods due to the sign problem. Several variational methods based on ansatz wave functions have however been applied to this paradigmatic model of frustrated quantum magnetism, sometimes obtaining conflicting results due to a complex energy landscape with various ground-state candidates which are close in energy yet with incompatible forms of order [45–50]. The emerging consensus regarding the nature of the ground state is that increasing the ratio $J _ { 2 } / J _ { 1 }$ , the ground states display a long-range N´eel order for $J _ { 2 } / J _ { 1 } \lesssim 0 . 4 5$ , followed by a spin liquid without any form of long-range order $( 0 . 4 5 \lesssim J _ { 2 } / J _ { 1 } \lesssim 0 . 5 5 )$ , then long-range dimer correlations $( 0 . 5 5 \lesssim J _ { 2 } / J _ { 1 } \lesssim 0 . 6 1 )$ , and finally long-range columnar antiferromagnetic order for $0 . 6 1 \lesssim J _ { 2 } / J _ { 1 }$ [51–54] (the precise boundaries of these phases remain debated). All those results are established by variational methods on different geometries.

Ground-state energy. Again, we first compute SDP lower bounds on the energy, which complement variational methods. We present results for $L = 6 ,$ 8 in Appendix G 1 (see Figs. 13 and 14), and for $L = 1 0$ in Fig. 10 (data are, respectively, given in Tables XI–XIII). We compare them with state-of-the-art upper bounds obtained by DMRG [49] and neural network (NN) wave functions [50] (very similar upper bounds were recently obtained also by machinelearning inspired variational states [52]). Note in particular that size L 10 (namely, N 100 qubits) is not achievable with exact methods, so that combining upper and lower bounds become very relevant to constrain ground-state properties. Combining variational upper bounds and SDP lower bounds allows us to sandwich the true ground-state energy with a few percent of relative accuracy (Table XIII).

Spin correlations. Finally, the SDP approach can also be applied to deliver certified bounds on relevant observables in regimes inaccessible to exact numerical methods, such as the $J _ { 1 } { - } J _ { 2 }$ model on a square lattice for $L = 1 0 .$ Constraining the energy to lie in between the maximal lower bound (as obtained by the SDP) and the minimal upper bound (as obtained using variational methods), we obtain certified bounds on first- and second-neighbor (diagonal) correlations in the exact ground state. The monomial list that we use to bound both the energy and spin correlations is the same as the one in Sec. IV D for the square-lattice Heisenberg model.

![](images/e69b7e542e1770267e85a7966d79a8851e81c397556dd4c780e67985dfa3cf46.jpg)  
FIG. 11. Bounds for the correlations Cð0; 1Þ of the 2D $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square lattice of dimension $L = 1 0$ (data in Table XIV).

The results are respectively displayed in Figs. 11 and 12 (data in Tables XIV and XV). We emphasize that this frustrated model for $N = 1 0 0$ spins is well beyond the capabilities of known exact methods such as exact diagonalization, so that the certified bounds offered by the SDP approach are especially insightful. We note in particular that SDP bounds are sufficiently accurate to certify the following.

(i) Correlations $C ( 0 , 1 )$ remain antiferromagnetic for all studied values of $J _ { 2 } ,$ as the computed upper bound is always negative.

![](images/25172ad0d9b93de481ca13db5dae3c97ebb1d52e43977b95942cd6424da6dcee.jpg)  
FIG. 12. Bounds for the correlations Cð1; 1Þ of the 2D $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square lattice of dimension $L = 1 0$ (data in Table XV).

(ii) Second-neighbor correlations experience a change of sign while varying the $J _ { 2 } / J _ { 1 }$ ratio, a behavior reminiscent of the 1D model studied in Sec. IV C. The transition occurs for a value of $J _ { 2 }$ in the range (0.45,0.6).

Again, this type of certification is impossible with previous approaches.

## V. VENUES FOR IMPROVEMENTS

In the landscape of numerical methods to address the quantum many-body problem, SDP-based approaches are conceptually unique in that they are the only ones to offer certified results, both on the energy of the ground state and on its properties. While the bounds we obtained for 1D systems are very accurate, they are looser for the more challenging situation of 2D systems, yet promising. Note also that in comparison with variational approaches, SDP relaxations are still in their infancy. Considerable improvement in the tightness of the delivered bounds can be expected in future implementations, as it happened in the classical context, where SDP techniques recently yielded spectacularly high accurate results in bounding correlation functions in two- and three-dimensional Ising models using the bootstrap framework [55]. In fact, our work already improves previous results using SDP relaxations in a manybody context by at least an order of magnitude [6,7,41].

Our considered SDP hierarchies apply to any generic polynomial optimization problem. However, tighter bounds can be obtained by adapting the relaxation to the specific model under study. While in our work we took advantage of several aspect of the structure of the tackled problem, we discuss in what follows several avenues that deserve further investigation in future works.

Sparsity and symmetry. A systematic study of the symmetries of the models would result in tighter bounds. Our work already exploits the sparsity and some symmetries of the considered models to significantly improve the scalability. However, we do not exhaust the structures of the models yet. For instance, we do not perform block diagonalization by exploiting permutation, mirror, or rotation symmetries of the models. Also, we do not exploit the fact that any entry of the moment matrix is either a real or a pure imaginary number.

Choice ofmonomials. An optimization of the best choice of monomials to the observable of interest would also result in tighter bounds. In our work, we choose the monomials based on the local operators appearing in the Hamiltonian. We heuristically optimize the monomial choice to tighten the bound on the ground-state energy. However, once the bounds on the energy are obtained, one could have modified the monomials in the SDP when studying other quantities, such as long-range correlations. In fact, it is reasonable to expect that there is a different optimal choice of monomials for each observable. Preliminary numerical studies suggest that the bounds on observables can be significantly improved by tailoring the monomial choice. We also note that machine learning can be employed to optimize the choice of monomials, as done in Ref. [56].

Optimality constraints. The solution to optimization problems have additional constraints that can be incorporated to the hierarchy. For instance, in many situations, such as for energy minimization, the searched state is an eigenstate of the polynomial to be optimized, the Hamiltonian in our case. This can be used to enforce additional polynomial constraints that are satisfied by the ground state; e.g., $\langle [ H , O ] \rangle _ { \mathrm { G S } } = 0$ for any operator O. In this sense, recent works, Refs. [57,58], provide other ground-state relaxations that exploit the optimality constraints. Interestingly, these constraints allow deriving certifiable bounds on the value of any observable without the need for upper bounds on the energy. Reference [58] is in fact more general and shows how to extend the Karush-Kuhn-Tucker optimality conditions, well known in classical optimization, to the noncommuting case. It is also reported in Ref. [59] that adding entropy constraints could strengthen the SDP bounds on ground-state problems. Note that as the SDP hieararchy, when increasing the relaxation order, converges to the exact ground-state solution where these constraints are automatically satisfied, such additional constraints are in principle not needed. However, in practice, imposing them may significantly improve the results at finite steps of the relaxation.

Variational information. A better use of all the information available in the variational state, beyond energy upper bound as considered here, may improve the bounds. For instance, from the variational result and the fact that the ground state is an eigenstate, one not only knows that $\langle H \rangle \leq E _ { \mathcal { A } }$ , but also all its moments, that is, $\left. H ^ { n } \right. \leq E _ { \mathcal { A } } ^ { n }$ for all n (for that one requires that the Hamiltonian is positive, which can be enforced by using any ground-state energy lower bound). These are polynomial constraints, and hence can be implemented in SDP hierarchies. Other information about the state resulting from the variational method could also be used. A remarkable example is provided in Ref. [60], where the tensor resulting from DMRG optimizations is used to improve the lower bounds on ground-state energies.

Dimension constraints. Adapting the method to take advantage of the finite dimensionality of each system could also result in tighter bounds. Here we have used the NPA hierarchy for polynomial optimizations, where operators are defined for arbitrary dimension, and combined it with upper bounds from variational approaches. However, most Hamiltonians are defined by polynomials of operators acting over a given finite dimensional space. As explained, while for the spin-1=2 models studied here the dimension constraint is eventually recovered from convergence and the Pauli relations; for practical purposes it may be convenient to impose dimension constraints at each finite step. There indeed exist SDP hierarchies that are tailored to a given dimension, a remarkable example being the one introduced in Ref. [60].

Numerical methods. On the numerical side, some of the lower bounds based on a solution returned by an SDP solver may come together with unsatisfying numerical feasibility status. Therefore, another interesting research direction is to obtain truly certified lower bounds based on exact rational arithmetic. For this, one could design a postprocessing method, relying on either rigorous interval arithmetic or rounding-projection techniques, in the same spirit as in Refs. [61,62]. On the other hand, the SDP in our work involves complex numbers and we reformulate it as a real SDP to feed an SDP solver designed only for real numbers. However, SDP solvers natively supporting complex numbers may handle it more efficiently. Also, the SDPs arising from the NPA hierarchy possess some special structures (e.g., low-rank optimal solutions, unit diagonal) which could be exploited to design more efficient SDP algorithms as in Ref. [63]. We can thus rely on a structureexploiting SDP solver to obtain tighter bounds and to approach models of larger size in the future.

Investigating all these ideas would most probably lead to significant improvement on the tightness of the SDP bounds, especially in the most challenging case of 2D models. It is worth mentioning that many of the previous ingredients and constructions can often be arranged into a single SDP relaxation that combines the benefits of each of them.

All the previous points have focused on methods and ideas to improve the bounds. We would like to conclude this section presenting a couple of applications of relaxations that go beyond what is studied here.

Thermodynamic limit. While our work has focused on systems consisting of a finite number of particles, the thermodynamic limit can also be tackled by SDP relaxations. The constructions ofRefs. [57,58,60] mentioned above are in fact presentedin thislimit.But ourapproachcanalso be easily adapted to this situation using similar arguments as in [60]. Remarkably, Ref. [59] goes beyond ground-state problems and provides SDP relaxations converging to any finite temperature equilibrium state in the thermodynamic limit, hence obtaining bounds valid for any equilibrium state.

Spontaneous symmetry breaking from local observables bounds. One could identify spontaneous symmetry breaking by looking at the bounds on local observables, instead of long-range correlations as attempted in the present work. For instance, in the considered Heisenberg models, one could study lower and upper bounds on the local magnetization $m = \langle \sigma _ { i } ^ { z } \rangle$ . In the absence of spontaneous symmetry breaking, $m = 0 .$ , while $m = \pm m _ { 0 }$ signals the onset of long-range order in the thermodynamic limit. We expect that the latter case would manifest itself in the upper (lower) bound saturating to $m _ { 0 } \left( - m _ { 0 } \right)$ while increasing the level of the SDP hierarchy. Such behavior is indeed reported in a recent and related study in the case of the transverse-field Ising model [57]. Investigating the nature of the ground state of, e.g., the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model in the highly frustrated parameter regime (Sec. IV E) represents a very exciting and relevant application of the SDP approach.

## VI. CONCLUSION

In this work we have shown how SDP relaxations of polynomial optimization problems when combined with upper bounds obtained through variational methods can provide certifiable bounds on ground-state properties beyond energy. We have illustrated the potentialities of the method in 1D and 2D Heisenberg models. The choice is motivated by their rich phenomenology, the existence of previous results to benchmark our results, and their symmetries, which allow us to reach large system sizes. However, the method is general and can be applied to essentially any many-body Hamiltonian. In fact, the method can be combined with any variational approach, including upper bounds to ground-state energies obtained using variational quantum hardware or simulators, to provide certifiable bounds on any other observable of interest.

There are many natural continuations of our results that are worth considering: (1) apply the introduced approach to other relevant models in physics, for instance, fermions; (2) validate the output of existing quantum simulators on specific finite-size instances of quantum many-body problems; (3) establish phase diagrams of quantum many-body Hamiltonians directly in the thermodynamic limit; (4) improve the scalability of the method, especially by making use of the physical properties of the considered Hamiltonian model. While being at the moment more limited in terms of scalability, it is our strong belief that the considered techniques will play an important role in complementing the results of variational methods and, therefore, become a central tool to understand the physics of interacting many-body quantum systems.

Our codes for reproducing the results are available online [38].

## ACKNOWLEDGMENTS

We thank Miguel Navascu´es, Luca Tagliacozzo, and Filippo Vicentini for discussions. This work is supported by the ERC AdG CERQUTE, the Government of Spain (NextGenerationEU PRTR-C17.I1 and Quantum in Spain, Severo Ochoa CEX2019-000910-S), Fundació Cellex, Fundació Mir-Puig, Generalitat de Catalunya (CERCA programme), the AXA Chair in Quantum Information Science, EU projects PASQUANS2, NEQST, and Quantera Veriqtas, the National Natural Science Foundation of China under Grant No. 12201618, the European Union Horizon’s 2020 research and innovation programme under the Marie Sklodowska Curie Grant Agreement No. 101031549 (QuoMoDys), the NSF Grant No. OAC-1835443 and the ERC Adv. Grant Grant

Agreement No. 885682. Research at the Perimeter Institute for Theoretical Physics is supported by the Government of Canada through the Department of Innovation, Science and Economic Development Canada and by the Province of Ontario through the Ministry of Research, Innovation and Science. V. M. was supported by the FastQI grant funded by the Institut Quantique Occitan, the PHC Proteus Grant No. 46195TA, the European Union’s Horizon 2020 research and innovation programme under the Marie Skłodowska-Curie Actions, Grant Agreement No. 813211 (POEMA), by the AI Interdisciplinary Institute ANITI funding, through the French “Investing for the Future $\mathrm { P I A } 3 ^ { \circ }$ program under the Grant Agreement No. ANR-19-PI3A-0004 as well as by the National Research Foundation, Prime Minister’s Office, Singapore under its Campus for Research Excellence and Technological Enterprise (CREATE) program. This work was partially performed using HPC resources from CALMIP (Grant No. 2023-P23035). M. O. R. acknowledges funding by the ANR for the JCJC grant LINKS (ANR-23- CE47-0003)

## APPENDIX A: ANDERSON BOUND

In this appendix, we illustrate the concept of Anderson bound to obtain lower bounds on ground-state energies. For the sake of concreteness and simplicity, we consider a onedimensional model with translation invariance and PBC, although the idea is straightforward to extend to other cases. The Hamiltonian is of the form $\begin{array} { r } { H = \sum _ { i = 1 } ^ { N } h _ { i } } \end{array}$ , with $h _ { i }$ acting in the neighborhood of site i. We then define the restricted Hamiltonian $\begin{array} { r } { H _ { i } ( K ) = \sum _ { j = i } ^ { K } h _ { j } } \end{array}$ for $K < N$ . We may rewrite the full Hamiltonian as $\begin{array} { r } { H = K ^ { - 1 } \sum _ { i = 1 } ^ { N } H _ { i } ( K ) } \end{array}$ with the $1 / K$ prefactor compensating for the fact that all individual terms $h _ { i }$ are repeated K times in the sum. The Anderson bound is then obtained by noting that for any state $| \psi \rangle , \langle \psi | H _ { i } ( K ) | \psi \rangle$ cannot be smaller than the smallest eigenvalue of $H _ { i } ( K )$ , namely, to the ground-state energy of $H _ { i } ( K )$ . This holds in particular when jψi is the ground state of H. As $H _ { i } ( K )$ describes the initial model on a cluster of K sites with OBC, we conclude that

$$
E _ { \mathrm { P B C } } ( N ) \geq { \frac { N } { K } } E _ { \mathrm { O B C } } ( K ) ,\tag{ðA1Þ}
$$

or equivalently,

$$
\begin{array} { r } { e _ { \mathrm { P B C } } ( N ) \geq e _ { \mathrm { O B C } } ( K ) . } \end{array}\tag{ðA2Þ}
$$

## APPENDIX B: SDP REDUCTIONS BY EXPLOITING STRUCTURE

In this appendix, we further discuss how to implement symmetries of the problem in the SDP algorithm to reduce

the number of free variables in the implementation. We start by restating the main problem for completeness.

The ground-state energy of the Heisenberg model is the optimum of the following noncommutative polynomial optimization problem:

$$
\operatorname* { m i n } _ { \{ | \psi \rangle , \sigma _ { i } ^ { a } \} } \quad \langle \psi | H | \psi \rangle
$$

such that ðσ<sup>a</sup><sub>i</sub> Þ<sup>2</sup> <sub>¼</sub> 1; i <sub>¼</sub> 1; …; N; a ∈ fx; y; zg;

$$
\begin{array} { r l } & { \sigma _ { i } ^ { x } \sigma _ { i } ^ { y } = \mathbf { i } \sigma _ { i } ^ { z } , \quad \sigma _ { i } ^ { y } \sigma _ { i } ^ { x } = - \mathbf { i } \sigma _ { i } ^ { z } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { y } \sigma _ { i } ^ { z } = \mathbf { i } \sigma _ { i } ^ { x } , \quad \sigma _ { i } ^ { z } \sigma _ { i } ^ { y } = - \mathbf { i } \sigma _ { i } ^ { x } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { z } \sigma _ { i } ^ { x } = \mathbf { i } \sigma _ { i } ^ { y } , \quad \sigma _ { i } ^ { x } \sigma _ { i } ^ { z } = - \mathbf { i } \sigma _ { i } ^ { y } , i = 1 , . . . , N , } \\ & { \sigma _ { i } ^ { a } \sigma _ { j } ^ { b } = \sigma _ { j } ^ { b } \sigma _ { i } ^ { a } , 1 \leq i \neq j \leq N ; a , b \in \{ x , y , z \} . } \end{array}\tag{ðB1Þ}
$$

The NPA hierarchy [9] can be then applied to Eq. (B1) yielding a nondecreasing sequence of lower bounds on the ground-state energy. Specifically, suppose that $B _ { d }$ is a monomial basis (i.e., a subset of monomials with respect to the noncommutating variables $\{ \sigma _ { i } ^ { a } \} _ { i = 1 , \ldots , N , a \in \{ x , y , z \} } )$ up to degree d. Then the dth order moment relaxation of the NPA hierarchy for Eq. (B1) is given by

$$
\begin{array} { r l } { \underset { \left\{ \left. v ^ { \dagger } w \right. \right\} } { \mathrm { m i n } } } & { \left. H \right. } \\ { \mathrm { s u c h \ t h a t } } & { \mathbf { M } _ { d } \succeq 0 , } \\ & { \mathbf { M } _ { d } \mathrm { ~ o b e y s ~ s o m e ~ m o m e n t ~ r e p l a c e m e n t ~ r u l e s , } } \end{array}\tag{ðB2Þ}
$$

where ${ { \mathbf { M } } _ { d } }$ is the moment matrix indexed by $B _ { d }$ with $[ \mathbf { M } _ { d } ] _ { v w } = \langle v ^ { \dagger } w \rangle$ . The decision variables of Eq. (B2) are the moments $\langle v ^ { \dagger } w \rangle , v , w \in B _ { d }$ . Note that the equality constraints in Eq. (B1) give rise to the following replacement rules on monomials:

$$
( \sigma _ { i } ^ { a } ) ^ { 2 } \longrightarrow 1 , \qquad i = 1 , . . . , N , a \in \{ x , y , z \} ,\tag{ðB3aÞ}
$$

$$
\sigma _ { i } ^ { x } \sigma _ { i } ^ { y } \longrightarrow \mathbf { i } \sigma _ { i } ^ { z } , \qquad i = 1 , . . . , N ,\tag{ðB3bÞ}
$$

$$
\sigma _ { i } ^ { y } \sigma _ { i } ^ { x } \longrightarrow - { \bf i } \sigma _ { i } ^ { z } , \qquad i = 1 , . . . , N ,\tag{ðB3cÞ}
$$

$$
\sigma _ { i } ^ { y } \sigma _ { i } ^ { z } \longrightarrow \mathbf { i } \sigma _ { i } ^ { x } , \qquad i = 1 , . . . , N ,\tag{ðB3dÞ}
$$

$$
\sigma _ { i } ^ { z } \sigma _ { i } ^ { y } \longrightarrow - \mathbf { i } \sigma _ { i } ^ { x } , \qquad i = 1 , . . . , N ,\tag{ðB3eÞ}
$$

$$
\sigma _ { i } ^ { z } \sigma _ { i } ^ { x } \longrightarrow { \mathbf i } \sigma _ { i } ^ { y } , \qquad i = 1 , . . . , N ,\tag{ðB3fÞ}
$$

$$
\sigma _ { i } ^ { x } \sigma _ { i } ^ { z } \longrightarrow - { \bf i } \sigma _ { i } ^ { y } , \qquad i = 1 , . . . , N ,\tag{ðB3gÞ}
$$

$$
\sigma _ { i } ^ { a } \sigma _ { j } ^ { b } \longrightarrow \sigma _ { j } ^ { b } \sigma _ { i } ^ { a } , ~ 1 \le i \ne j \le N , a , b \in \{ x , y , z \} .\tag{ðB3hÞ}
$$

For any monomial u, by applying the above replacement rules, we can reduce it to the normal form $\mathrm { N F } ( u ) : = c \sigma _ { i _ { 1 } } ^ { a _ { 1 } } \times$ $\sigma _ { i _ { 2 } } ^ { a _ { 2 } } \cdot \cdot \cdot \sigma _ { i _ { r } } ^ { a _ { r } }$ , with $c \in \{ 1 , - 1 , \mathbf { i } , - \mathbf { i } \} , 1 \leq i _ { 1 } < i _ { 2 } < \cdots < i _ { r } \leq N$ It follows that the moment matrix $\mathbf { M } _ { d }$ satisfies the moment replacement rule: $\langle u \rangle = \langle \mathrm { N F } ( u ) \rangle$ for all entries hui of $\mathbf { M } _ { d } .$

## 1. Sparsity

In order to exploit the sparsity of the Heisenberg model, for each degree d, we pick monomials that are supported on contiguous sites. Specifically, for the 1D Heisenberg model, we let

$$
\begin{array} { r l } & { \mathcal { P } _ { d } : = \{ \sigma _ { i } ^ { a _ { 1 } } \sigma _ { i + 1 } ^ { a _ { 2 } } . . . \sigma _ { i + d - 1 } ^ { a _ { d } } | i \in \{ 1 , . . . , N \} , } \\ & { \quad a _ { j } \in \{ x , y , z \} , \qquad j = 1 , . . . , d \} . } \end{array}
$$

Then at relaxation order d, we use the sparse monomial basis $B _ { d } = \cup _ { i = 0 } ^ { d } \mathcal { P } _ { i }$ instead of the full monomial basis. Moreover, to capture long-range correlations, we also include the monomials of form $\sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b }$ with $j = 2 , . . . , r$ and $a , b \in \{ x , y , z \}$ in the monomial basis $B _ { d }$ . For the 2D Heisenberg model, we use the following sparse monomial basis (d ≔ 4):

$$
\begin{array} { r l } & { \mathcal { B } _ { d } = \{ 1 , \sigma _ { ( i , j ) } ^ { a } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + r _ { 1 } , j + r _ { 2 } ) } ^ { b } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i + 1 , j + 1 ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i - 1 , j + 1 ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i + 1 , j + 1 ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i - 1 , j ) } ^ { b } \sigma _ { ( i - 1 , j + 1 ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i + 2 , j ) } ^ { c } , } \\ & { \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i , j + 1 ) } ^ { b } \sigma _ { ( i , j + 2 ) } ^ { c } , \sigma _ { ( i , j ) } ^ { a } \sigma _ { ( i + 1 , j ) } ^ { b } \sigma _ { ( i , j + 1 ) } ^ { c } \sigma _ { ( i + 1 , j + 1 ) } ^ { d } } \\ &  | { _ { \ : i } , j \in \{ 1 , 2 , \ldots , L \} , r _ { 1 } , r _ { 2 } \in \{ - 3 , - 2 , \ldots , 3 \} , } \\ &  { _ { \ : a , b , c , d \in \{ x , y , z \} \} } . } \end{array}
$$

The resulting SDP relaxations are more efficient to solve but possibly lead to more conservative lower bounds. We emphasize that similar reduction of the monomial basis already appeared in the related literature. In the context of quantum information theory, we refer to Ref. [64] where the authors obtain upper bounds on maximal violations of Bell inequalities after random selection of a subset of monomials with given degrees. For general (non)commutative polynomial optimization problems, one can exploit either correlative sparsity [65,66], occurring when there are few correlations between the variables of the input problem, or term sparsity [67,68], occurring when there are a small number of terms involved in the input problem by comparison with the fully dense case. The interested reader is referred to Ref. [69] for a recent monograph on this topic.

## 2. Symmetry

## a. Sign symmetry of the model

We can observe that the feasible set of Eq. (B1) is invariant under the substitution of two of the three variables, $\mathrm { e . g . , } \sigma _ { i } ^ { x }$ and $\sigma _ { i } ^ { y }$ of a given site into their opposite, $\mathrm { e . g . } , - \sigma _ { i } ^ { x }$ and $- \sigma _ { i } ^ { y }$ . In order for any objective functions of the form Eq. (7) to also be invariant, we need to consider the same substitutions for all the sites. There are therefore three substitutions:

$$
s _ { x y } \colon ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( - \sigma _ { i } ^ { x } , - \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } ,\tag{ðB4aÞ}
$$

$$
s _ { y z } \colon ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( \sigma _ { i } ^ { x } , - \sigma _ { i } ^ { y } , - \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } ,\tag{ðB4bÞ}
$$

$$
s _ { z x } \colon ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( - \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , - \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } .\tag{ðB4cÞ}
$$

Note that $s _ { z x }$ is the composition of $s _ { x y }$ and $s _ { y z }$ , so we only need to consider the invariance under two of the three substitutions.

For each monomial $m , s _ { x y } ( m ) [ s _ { y z } ( m ) ]$ is either m $\mathrm { o r } \ - m .$ Similarly to Sec. III.C of Ref. [70], for each monomial m, we consider its signature as the vector $[ s _ { x y } ( m ) / m , s _ { y z } ( m ) / m ] \in \{ - 1 , 1 \} ^ { 2 }$ . Suppose that the monomial basis $B _ { d }$ is arranged such that each of the four groups of monomials with the same signature appear contiguously. Note that a product of two monomials is invariant under the sign symmetries if and only if it is the product of two monomials of the same signature. The moments of symmetric monomials therefore form a block diagonal structure of four blocks in the moment matrix. Thus, we can reduce the large positive semidefinite matrix $\mathbf { M } _ { d }$ into four smaller positive semidefinite submatrices as shown in Theorem 4 of

TABLE I. Monomials indexing the sign symmetry blocks when d <sub>¼</sub> 4.
<table><tr><td>Signature</td><td>Monomials</td></tr><tr><td>(1, 1)</td><td> $1 , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { c } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { a } ,$   $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { a } ,$   $a \neq b \neq c \in \{ x , y , z \} , i = 1 , . . . , N , j = 1 , . . . , r$ </td></tr><tr><td>(1, −1)</td><td>σ,σσi+j,+1σ+2,σσi+1σi+2  $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { z } \sigma _ { i + 2 } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { z } , \sigma _ { i } ^ { z } \sigma _ { i + 1 } ^ { z } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } ,$   $\sigma _ { i } ^ { z } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { z } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { z } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { z } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { z } \sigma _ { i + 2 } ^ { z } \sigma _ { i + 3 } ^ { b } ,$   $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { z } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { z } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { z } \sigma _ { i + 3 } ^ { z } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } ,$   $\sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { a } ,$ </td></tr><tr><td>(−1,1)</td><td> $a \neq b \in \{ x , y \} , i = 1 , . . . , N , j = 1 , . . . , r$   $\sigma _ { i } ^ { x } , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b } , \sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { x } \sigma _ { i + 2 } ^ { x } , \sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { a } ,$   $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { x } \sigma _ { i + 2 } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { x } , \sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { x } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { x } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { x } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { x } \sigma _ { i + 2 } ^ { x } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { x } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { x } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { x } \sigma _ { i + 3 } ^ { x } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td> $\sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { a } ,$ </td></tr><tr><td></td><td> $a \neq b \in \{ y , z \} , i = 1 , . . . , N , j = 1 , . . . , r$ </td></tr><tr><td>(-1,-1)</td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { y } , \sigma _ { i } ^ { a } \sigma _ { i + j } ^ { b } , \sigma _ { i } ^ { y } \sigma _ { i + 1 } ^ { y } \sigma _ { i + 2 } ^ { y } , \sigma _ { i } ^ { y } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { a } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { y } \sigma _ { i + 2 } ^ { a } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { y } , \sigma _ { i } ^ { y } \sigma _ { i + 1 } ^ { y } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td> $\sigma _ { i } ^ { y } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { y } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { y } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { y } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { y } \sigma _ { i + 2 } ^ { y } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { y } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { y } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { y } \sigma _ { i + 3 } ^ { y } , \sigma _ { i } ^ { a } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td> $\sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { a } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { a } \sigma _ { i + 3 } ^ { b } , \sigma _ { i } ^ { b } \sigma _ { i + 1 } ^ { b } \sigma _ { i + 2 } ^ { b } \sigma _ { i + 3 } ^ { a } ,$ </td></tr><tr><td></td><td></td></tr><tr><td></td><td></td></tr><tr><td></td><td> $a \neq b \in \{ x , z \} , i = 1 , . . . , N , j = 1 , . . . , r$ </td></tr></table>

Ref. [70] in the commutative case, each indexed by monomials with the same signature. For the 1D model and $d = 4$ , the partition of monomials is given in Table I. The 2D case is similar.

## b. Sign symmetry of the Hamiltonian

The Hamiltonian H in Eq. (B1) may have more sign symmetries. For example, consider the Heisenberg model, where the Hamiltonian H is invariant under the substitutions:

$$
\begin{array} { r } { ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( - \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } , } \end{array}\tag{ðB5aÞ}
$$

$$
\begin{array} { r } { ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( \sigma _ { i } ^ { x } , - \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } , } \end{array}\tag{ðB5bÞ}
$$

$$
\begin{array} { r } { ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } \longrightarrow ( \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , - \sigma _ { i } ^ { z } ) _ { i = 1 } ^ { N } . } \end{array}\tag{ðB5cÞ}
$$

Besides the zero entries given in Appendix B 2 a, these additional sign symmetries of the Hamiltonian yield extra zero entries of the moment matrix: $\langle u \rangle = 0$ if $\mathrm { N F } ( u )$ is variant under the transformations Eq. (B5).

Note that symmetry reduction usually applies to any convex problem with symmetric objective and symmetric feasible set. In this case, the symmetry of the feasible set is not apparent because the replacement rules are not symmetric; e.g., replacing $\sigma _ { i } ^ { x } \sigma _ { i } ^ { y }$ by iσ<sup>z</sup> is not symmetric under any of the substitutions (B5). We can show the symmetry of the set of sums of Hermitian squares using (1) their connection with the set of strictly positive Hermitian elements over the quotient ring (detailed below) and (2) the fact that the Hamiltonian is invariant under the substitutions Eq. (B5).

Indeed, let us denote the noncommutative polynomial ring by $\mathbb { C } \langle \{ \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } \} _ { i = 1 } ^ { N } \rangle$ and the ideal generated by the equality constraints of Eq. (B1) by I. Define the set $\Omega : = \{ \mathrm { N F } ( u ) |$ uis a monomial in $\{ \sigma _ { i } ^ { x } , \sigma _ { i } ^ { y } , \sigma _ { i } ^ { z } \} _ { i = 1 } ^ { N } \}$ Then the optimization problem Eq. (B1) is equivalent to the unconstrained optimization problem, min $\{ \vert \psi \rangle , \sigma _ { i } ^ { a } \}  \left. \psi \vert H \vert \psi \right.$ considered in the quotient ring $\mathbb { C } \langle \{ \sigma _ { i } ^ { x } , \dot { \sigma _ { i } ^ { y } } , \sigma _ { i } ^ { z } \} _ { i = 1 } ^ { N } \rangle /$ $I \cong \mathbb { C } \langle \Omega \rangle$ . Let us denote by S the group of additional sign symmetries given by Eq. (B5) and by $\Sigma _ { S }$ the set of sums of Hermitian squares of $\mathbb { C } \langle \Omega \rangle$ , that are invariant under S after conversion to normal form, i.e., elements of the form $\begin{array} { r } { h = \sum _ { j } p _ { j } ^ { \dagger } p _ { j } , p _ { j } \in \mathbb { C } \langle \Omega \rangle } \end{array}$ , such that $s [ \mathrm { N F } ( h ) ] = \mathrm { N F } ( h )$ for any $s \in S .$ Then one can show that any strictly positive Hermitian element of ChΩi that is invariant under S lies in $\Sigma _ { S }$ by Ref. [10], the proof being very similar to the one of Proposition 3.1 of Ref. [71]. Here “strict positivity” should be understood as strict positivity over all possible evaluations in Hilbert spaces, as detailed, e.g., in Sec. 2.2 of Ref. [71]. By duality one considers optimization over linear functionals non-negative on $\Sigma _ { S } ,$ , which leads to an equivalent formulation of the above unconstrained optimization problem:

$$
\begin{array} { r l } { \underset { \mathrm { l i n e a r } \ell : \mathbb { C } \langle \Omega \rangle \to \mathbb { C } } { \mathrm { m i n } } } & { \ell ( H ) } \\ { \mathrm { s u c h ~ t h a t ~ } } & { \ell ( q ) \ge 0 \forall q \in \Sigma _ { S } , } \\ & { \ell ( p ^ { \dag } ) = \ell ( p ) ^ { * } \forall p \in \mathbb { C } \langle \Omega \rangle , } \\ & { \ell ( 1 ) = 1 . } \end{array}\tag{ðB6Þ}
$$

From any l feasible for the above problem (B6), let us define the linear functional $\ell _ { S } \colon \mathbb { C } \langle \hat { \Omega } \rangle \to \mathbb { C }$ by $\ell _ { S } ( p ) =$ $\textstyle 1 / { \left| S \right| } \sum _ { s \in S } \ell ( s ( p ) )$ for all $p \in \mathbb { C } \langle \Omega \rangle$ . Then it is clear that $\ell _ { S } ( H ) = \ell ( H )$ since H is invariant under the action of S. In addition, $\ell _ { S } ( 1 ) = 1 , \ell _ { S } ( p ^ { \dagger } ) = \ell ( p ) ^ { \ast }$ for all $p \in \mathbb { C } \langle \Omega \rangle$ and $\ell _ { S } ( q ) \geq 0$ for all $q \in \Sigma _ { S }$ . To prove the latter fact, we used the fact that one has $s ( q ) = q$ for any $s \in S$ and any $q \in \Sigma _ { S }$ written in normal form. Overall this shows that $\ell _ { S }$ is feasible for Eq. (B6) and yields the same objective value as the one with l.

To conclude, at each relaxation Eq. (B2) we can restrict ourselves to optimizing over linear functionals vanishing on variant elements of $\cdot _ { \mathbb { C } } ( \Omega )$ i under the transformations Eq. (B5). This boils down to setting every entry of the Hermitian moment matrix $\mathbf { M } = [ \ell ( v ^ { \dagger } w ) ] _ { v , w \in \Omega }$ from Eq. (B2) to $\langle u \rangle = 0$ if $\mathrm { N F } ( u )$ is variant under the transformations Eq. (B5).

## c. Translation symmetry

The translation symmetry of Eq. (B1) comes from the fact that the Hamiltonian H is invariant under any translation of sites, which implies

$$
\langle \upsilon ( u ) \rangle = \langle u \rangle ,\tag{ðB7Þ}
$$

where $\upsilon \colon i \longrightarrow i + k$ denotes a translation of sites with $k \in \{ 1 , . . . , L \} \ ( L : = N$ for the 1D Heisenberg model with N sites). This together with the PBC imposes a block structure on the moment matrix $\mathbf { M } _ { d }$ where each block is a circulant matrix of size L as long as the monomial basis $B _ { d }$ is appropriately sorted [7]. For example, consider in the 1D Heisenberg model the submatrix T ofthe moment matrix ${ { \mathbf { M } } _ { d } }$ indexed by $\{ \sigma _ { i } ^ { x } \} _ { i = 1 } ^ { N }$ . The translation symmetry implies $T _ { i , j } = T _ { j , i } = \langle \sigma _ { i } ^ { x } \sigma _ { j } ^ { x } \rangle = \langle \sigma _ { 1 } ^ { x } \sigma _ { j - i + 1 } ^ { x } \rangle$ . Therefore, T is a symmetric circulant matrix. Any circulant matrix of size L can be diagonalized by a discrete Fourier transform $P \in \mathbb { C } ^ { L \times L }$ with

$$
P _ { i , j } = \frac { 1 } { \sqrt { L } } \mathrm { e } ^ { - 2 \pi \mathbf { i } ( i - 1 ) ( j - 1 ) / L } , \qquad i , j = 1 , . . . , L .\tag{ðB8Þ}
$$

By virtue of this fact, we are able to further block diagonalize each block of the moment matrix $\mathbf { M } _ { d }$ provided in Appendix B 2 a.

Specifically, suppose that the monomial basis $B _ { d }$ is arranged such that monomials of the same type with varying site label i appear contiguously for $i = 1 , . . . , L$ $( \mathrm { e . g . } , \sigma _ { 1 } ^ { x } \sigma _ { 2 } ^ { x } , \sigma _ { 2 } ^ { x } \sigma _ { 3 } ^ { x } , . . . , \sigma _ { L } ^ { x } \sigma _ { 1 } ^ { x } )$ . Then the block of $\mathbf { M } _ { d }$ corresponding to the signature (1,1) is of the block form:

$$
\begin{array} { r } { G : = \left[ \begin{array} { l l l l l } { 1 } & { \mathbf { c } _ { 1 } ^ { \intercal } } & { \mathbf { c } _ { 2 } ^ { \intercal } } & { \cdot \cdot \cdot } & { \mathbf { c } _ { t } ^ { \intercal } } \\ { \mathbf { c } _ { 1 } } & { G _ { 1 , 1 } } & { G _ { 1 , 2 } } & { \cdot \cdot \cdot } & { G _ { 1 , t } } \\ { \mathbf { c } _ { 2 } } & { G _ { 2 , 1 } } & { G _ { 2 , 2 } } & { \cdot \cdot \cdot } & { G _ { 2 , t } } \\ { \vdots } & { \vdots } & { \vdots } & { \ddots } & { \vdots } \\ { \mathbf { c } _ { t } } & { G _ { t , 1 } } & { G _ { t , 2 } } & { \cdot \cdot \cdot } & { G _ { t , t } } \end{array} \right] , } \end{array}\tag{ðB9Þ}
$$

where $\mathbf { c } _ { j } : = ( c _ { j } , . . . , c _ { j } ) \in \mathbb { R } ^ { L }$ and each $G _ { j , k }$ is a circulant matrix. Let $U _ { G } = \mathrm { d i a g } ( 1 , P , . . . , P ) \in \mathbb { C } ^ { ( 1 + L t ) \times ( 1 + L t ) }$ . We have $G = U _ { G } D _ { G } U _ { G } ^ { \dagger }$ , where

$$
D _ { G } : = \left[ \begin{array} { c c c c c c } { 1 } & { \mathbf { d } _ { 1 } ^ { \intercal } } & { \mathbf { d } _ { 2 } ^ { \intercal } } & { \cdot \cdot } & { \mathbf { d } _ { t } ^ { \intercal } } \\ { \mathbf { d } _ { 1 } } & { D _ { G } ^ { 1 , 1 } } & { D _ { G } ^ { 1 , 2 } } & { \cdot \cdot } & { D _ { G } ^ { 1 , t } } \\ { \mathbf { d } _ { 2 } } & { D _ { G } ^ { 2 , 1 } } & { D _ { G } ^ { 2 , 2 } } & { \cdot \cdot } & { D _ { G } ^ { 2 , t } } \\ { \vdots } & { \vdots } & { \vdots } & { \ddots } & { \vdots } \\ { \mathbf { d } _ { t } } & { D _ { G } ^ { t , 1 } } & { D _ { G } ^ { t , 2 } } & { \cdot \cdot } & { D _ { G } ^ { t , t } } \end{array} \right] ,\tag{ðB10Þ}
$$

with $\mathbf { d } _ { j } : = ( c _ { j } \sqrt { L } , 0 , . . . , 0 ) \in \mathbb { R } ^ { L }$ and diagonal matrices $D _ { G } ^ { j , k }$ . Moreover, the other three blocks of $\mathbf { M } _ { d }$ respectively corresponding to the signatures $( 1 , - 1 ) , ( - 1 , 1 ) , ( - 1 , - 1 )$ are of the block form:

$$
\begin{array} { r } { \cal { H } : = \left[ \begin{array} { c c c c } { H _ { 1 , 1 } } & { H _ { 1 , 2 } } & { \cdots } & { H _ { 1 , s } } \\ { H _ { 2 , 1 } } & { H _ { 2 , 2 } } & { \cdots } & { H _ { 2 , s } } \\ { \vdots } & { \vdots } & { \ddots } & { \vdots } \\ { H _ { s , 1 } } & { H _ { s , 2 } } & { \cdots } & { H _ { s , s } } \end{array} \right] , } \end{array}\tag{ðB11Þ}
$$

where each $H _ { j , k }$ is a circulant matrix. Let $U _ { H } =$ diag $( P , . . . , P ) \in \mathbb { C } ^ { ( L s ) \times ( L s ) }$ . We have $H = U _ { H } D _ { H } U _ { H } ^ { \dagger } .$ where

$$
D _ { H } : = \left[ \begin{array} { c c c c } { D _ { H } ^ { 1 , 1 } } & { D _ { H } ^ { 1 , 2 } } & { \cdot \cdot \cdot } & { D _ { H } ^ { 1 , s } } \\ { D _ { H } ^ { 2 , 1 } } & { D _ { H } ^ { 2 , 2 } } & { \cdot \cdot \cdot } & { D _ { H } ^ { 2 , s } } \\ { \vdots } & { \vdots } & { \cdot } & { \vdots } \\ { D _ { H } ^ { s , 1 } } & { D _ { H } ^ { s , 2 } } & { \cdot \cdot } & { D _ { H } ^ { s , s } } \end{array} \right] ,\tag{ðB12Þ}
$$

with diagonal matrices $D _ { H } ^ { j , k }$ . By reordering rows and columns, both $D _ { G }$ and $D _ { H }$ have a block-diagonal form. Hence, the positive semidefiniteness of G and H can be imposed by requiring that each diagonal block of $D _ { G }$ and $D _ { H }$ is positive semidefinite.

Note that similar block-diagonalization techniques have also been obtained in the commutative polynomial optimization setting; see Ref. [72] for more details.

## d. Permutation symmetry

The permutation symmetry of Eq. (B1) comes from the fact that the Hamiltonian H is invariant under any permutation of $\{ x , y , z \}$ , which yields the following

moment replacement rule on the moment matrix $\mathbf { M } _ { d }$ (by a similar proof as in Appendix B 2 b):

$$
\langle \tau ( \sigma _ { i _ { 1 } } ^ { a _ { 1 } } \sigma _ { i _ { 2 } } ^ { a _ { 2 } } . . . \sigma _ { i _ { r } } ^ { a _ { r } } ) \rangle = \langle \sigma _ { i _ { 1 } } ^ { a _ { 1 } } \sigma _ { i _ { 2 } } ^ { a _ { 2 } } . . . \sigma _ { i _ { r } } ^ { a _ { r } } \rangle ,\tag{ðB13Þ}
$$

where $1 \leq i _ { 1 } < i _ { 2 } < \cdot \cdot \cdot < i _ { r } \leq N , a _ { 1 } , . . . , a _ { r } \in \{ x , y , z \}$ and τ denotes any permutation of $\{ x , y , z \}$

## e. Mirror symmetry

For a model supported on a 2D square lattice, there may exist an additional symmetry. Let us consider, for instance, the 2D Heisenberg model,

$$
H = \sum _ { a = x , y , z } \sum _ { i = 1 } ^ { L } \sum _ { j = 1 } ^ { L } \sigma _ { ( i , j ) } ^ { a } ( \sigma _ { ( i + 1 , j ) } ^ { a } + \sigma _ { ( i , j + 1 ) } ^ { a } ) ,\tag{ðB14Þ}
$$

supported on an $N = L \times L$ square lattice. The mirror symmetry of this 2D Heisenberg model means that the Hamiltonian H is invariant under the transformation $\omega : ( i , j ) \longrightarrow ( j , i )$ , which yields the following moment replacement rule on the moment matrix $\mathbf { M } _ { d } \mathbf { : }$

$$
\langle \omega ( u ) \rangle = \langle u \rangle .\tag{ðB15Þ}
$$

To summarize, for the 1D Heisenberg model, the SDP Eq. (B2) with $d = 4$ after reductions involves one positive semidefinite block of size $3 r + 2 8 , N - 1$ positive semidefinite blocks of size $3 r + 2 7 .$ , and 3N positive semidefinite blocks of size $2 r + 2 8 ;$ for the 2D Heisenberg model, the SDP Eq. (B2) with $d = 4$ after reductions involves one positive semidefinite block of size $1 2 9 L + 1 , L - 1$ positive semidefinite blocks of size 129L, and 3L positive semidefinite blocks of size 111L.

## APPENDIX C: IMPROVING SDP BOUNDSBY IMPOSING AN EXTRAPOSITIVITY CONSTRAINT

The bound given by the SDP relaxation for a fixed relaxation order can be improved by imposing an extra positivity constraint, namely that the k-body reduced density matrix $\rho _ { [ k ] }$ is positive. This constraint can be written as

$$
\rho _ { [ k ] } = \frac { 1 } { 2 ^ { k } } \sum _ { a _ { 1 } , \ldots , a _ { k } } \langle \sigma _ { 1 } ^ { a _ { 1 } } \sigma _ { 2 } ^ { a _ { 2 } } . . . \sigma _ { k } ^ { a _ { k } } \rangle \sigma _ { 1 } ^ { a _ { 1 } } \sigma _ { 2 } ^ { a _ { 2 } } . . . \sigma _ { k } ^ { a _ { k } } \succeq 0 ,\tag{ðC1Þ}
$$

where $a _ { i } \in \{ 0 , x , y , z \} , i = 1 , . . . , k$ (with $\sigma _ { i } ^ { 0 } = \mathbf { 1 } )$ . As Eq. (C1) is linear in the moments, we can add it to the constraints of $\operatorname { E q . }$ (10). In general, one expects that the larger $k ,$ the tighter the resulting bound. However, as $\rho _ { [ k ] }$ is a matrix of size $2 ^ { k } \times 2 ^ { k }$ , a large k also leads to an SDP of large size. In practice we notice that $k = 8$ achieves a good balance between the computational cost and the improvement of bounds.

TABLE II. Heisenberg chain energy in a system of N spins. r denotes the maximal distance between spins for two-body terms in the monomial list (see main text, Sec. IV B). Note that the relative accuracy (third column) is below $1 0 ^ { - 3 }$ for all sizes.
<table><tr><td>N</td><td> $E _ { \mathrm { D M R G } }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td> $\frac { E _ { \mathrm { D M R G } } - E _ { \mathrm { S D P } } } { \left| E _ { \mathrm { D M R G } } \right| }$ </td><td>r</td></tr><tr><td>6</td><td>-0.467129</td><td>-0.467129</td><td>0.000 000</td><td>3</td></tr><tr><td>10</td><td>-0.451545</td><td>-0.451545</td><td>0.000 000</td><td>5</td></tr><tr><td>14</td><td>-0.447396</td><td>-0.447 403</td><td>0.000 015</td><td>7</td></tr><tr><td>18</td><td>-0.445 708</td><td>-0.445 734</td><td>0.000 059</td><td>9</td></tr><tr><td>22</td><td>-0.444 858</td><td>-0.444 898</td><td>0.000 090</td><td>11</td></tr><tr><td>26</td><td>-0.444371</td><td>-0.444433</td><td>0.000141</td><td>13</td></tr><tr><td>30</td><td>-0.444 065</td><td>-0.444 151</td><td>0.000 193</td><td>15</td></tr><tr><td>34</td><td>-0.443 862</td><td>-0.443 964</td><td>0.000 231</td><td>17</td></tr><tr><td>38</td><td>-0.443 719</td><td>-0.443 833</td><td>0.000 257</td><td>19</td></tr><tr><td>42</td><td>-0.443 615</td><td>-0.443 737</td><td>0.000 275</td><td>21</td></tr><tr><td>46</td><td>-0.443 537</td><td>-0.443 666</td><td>0.000 290</td><td>23</td></tr><tr><td>50</td><td>-0.443 477</td><td>-0.443 610</td><td>0.000 300</td><td>26</td></tr><tr><td>60</td><td>-0.443 376</td><td>-0.443 517</td><td>0.000 318</td><td>30</td></tr><tr><td>80</td><td>-0.443 276</td><td>-0.443 538</td><td>0.000 591</td><td>20</td></tr><tr><td>100</td><td>-0.443 229</td><td>-0.443 593</td><td>0.000 820</td><td>20</td></tr></table>

## APPENDIX D: HEISENBERG CHAIN

In Table II, we provide the numerical data corresponding to Fig. 2 in the main text (Sec. IV B), namely the groundstate energy in the Heisenberg chain with PBC evaluated through both DMRG and SDP approaches.

## APPENDIX E: HEISENBERG CHAIN WITH SECOND-NEIGHBOR COUPLINGS

In this appendix, we provide numerical data related to the $J _ { 1 } { - } J _ { 2 }$ Heisenberg chain (Sec. IV C in the main text). We provide SDP and DMRG data for the ground-state energy for $N = 4 0$ spins as a function of $J _ { 2 }$ (Table III,

TABLE III. Ground-state energy in the Heisenberg chain with second-neighbour $( J _ { 2 } )$ for $N = 4 0$ spins, as evaluated by SDP and DMRG methods.
<table><tr><td> $J _ { 2 }$ </td><td> $E _ { \mathrm { D M R G } }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td> $\frac { E _ { \mathrm { D M R G } } - E _ { \mathrm { S D P } } } { \left| E _ { \mathrm { D M R G } } \right| }$ </td><td>d</td></tr><tr><td>0.1</td><td>-0.42581</td><td>-0.42585</td><td>0.00011</td><td>4</td></tr><tr><td>0.2</td><td>-0.40892</td><td>-0.40893</td><td>0.000 02</td><td>4</td></tr><tr><td>0.24117</td><td>-0.40233</td><td>-0.40234</td><td>0.000 02</td><td>4</td></tr><tr><td>0.3</td><td>-0.393 42</td><td>-0.39346</td><td>0.000 12</td><td>4</td></tr><tr><td>0.4</td><td>-0.38055</td><td>-0.38092</td><td>0.000 98</td><td>4</td></tr><tr><td>0.5</td><td>-0.37500</td><td>-0.37500</td><td>0.000 00</td><td>4</td></tr><tr><td>0.6</td><td>-0.38081</td><td>-0.38167</td><td>0.002 26</td><td>4</td></tr><tr><td>0.7</td><td>-0.39721</td><td>-0.39952</td><td>0.005 82</td><td>4</td></tr><tr><td>0.8</td><td>-0.42177</td><td>-0.42613</td><td>0.010 35</td><td>4</td></tr><tr><td>0.9</td><td>-0.45206</td><td>-0.45839</td><td>0.01401</td><td>4</td></tr><tr><td>1.0</td><td>-0.48657</td><td>-0.49446</td><td>0.016 20</td><td>4</td></tr><tr><td>1.5</td><td>-0.68570</td><td>-0.69570</td><td>0.01458</td><td>4</td></tr><tr><td>2.0</td><td>-0.902 42</td><td>-0.91010</td><td>0.008 52</td><td>4</td></tr></table>

TABLE IV. Ground-state energy lower bound in the Heisenberg chain with second neighbor $( J _ { 2 } )$ for $N = 1 0 0$ spins, as evaluated by the SDP algorithm.
<table><tr><td> $J _ { 2 }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td>r</td><td> $d$ </td></tr><tr><td>0.1</td><td>-0.425 583 85</td><td>20</td><td>3</td></tr><tr><td>0.2</td><td>-0.40861848</td><td>20</td><td>3</td></tr><tr><td>0.24117</td><td>-0.402 051 47</td><td>20</td><td>3</td></tr><tr><td>0.3</td><td>-0.393 260 97</td><td>20</td><td>3</td></tr><tr><td>0.4</td><td>-0.380 88778</td><td>20</td><td>3</td></tr><tr><td>0.5</td><td>-0.375 000 00</td><td>20</td><td>3</td></tr><tr><td>0.6</td><td>-0.38215931</td><td>20</td><td>3</td></tr><tr><td>0.7</td><td>-0.400 393 65</td><td>20</td><td>3</td></tr><tr><td>0.8</td><td>-0.427 07445</td><td>20</td><td>3</td></tr><tr><td>0.9</td><td>-0.459 233 92</td><td>20</td><td>3</td></tr><tr><td>1.0</td><td>-0.495 250 52</td><td>20</td><td>3</td></tr><tr><td>1.5</td><td>-0.696306 83</td><td>20</td><td>3</td></tr><tr><td>2.0</td><td>-0.91191391</td><td>20</td><td>3</td></tr></table>

TABLE V. Heisenberg chain with second-neighbor couplings. Spin-spin correlation at first neighbor $( N = 4 0 )$
<table><tr><td></td><td>SDP lower bound</td><td> $C ( 1 ) _ { \mathrm { D M R G } }$ </td><td>SDP upper bound</td></tr><tr><td>0.1</td><td>-0.147 860 74</td><td>-0.147743 032 5</td><td>-0.147 657 20</td></tr><tr><td>0.2</td><td>-0.147 292 08</td><td>-0.147 169 525</td><td>-0.14706027</td></tr><tr><td>0.241167</td><td>-0.146 861 85</td><td>-0.1467200175</td><td>-0.146553 61</td></tr><tr><td>0.3</td><td>-0.146 033 55</td><td>-0.145 677 69</td><td>-0.14503139</td></tr><tr><td>0.4</td><td>-0.143 040 80</td><td>-0.140743 37</td><td>-0.13719501</td></tr><tr><td>0.5</td><td>-0.125 86317</td><td>-0.125</td><td>-0.124 123 05</td></tr><tr><td>0.6</td><td>-0.111 02647</td><td>–0.106 575 027</td><td>-0.09321750</td></tr><tr><td>0.7</td><td>-0.094 752 76</td><td>-0.083701 0968</td><td>-0.06511861</td></tr><tr><td>0.8</td><td>-0.08121743</td><td>-0.066257 223 4</td><td>-0.044 25710</td></tr><tr><td>0.9</td><td>-0.07047691</td><td>-0.0539501872</td><td>-0.030 55534</td></tr><tr><td>1.0</td><td>-0.06230067</td><td>-0.0413538</td><td>-0.022 83913</td></tr><tr><td>1.5</td><td>-0.036 873 37</td><td>-0.015151 81</td><td>-0.007 62655</td></tr><tr><td>2.0</td><td>-0.024 56216</td><td>-0.00916219</td><td>-0.00477422</td></tr></table>

corresponding to Fig. 3 in the main text)), as well as SDP data for $N = 1 0 0$ spins (Table IV). In both tables, the last column indicates the degree d of the monomials to construct the moment matrix, as explained in Appendix B.

We also provide numerical data for the spin-spin correlations in a system with $N = 4 0$ spins with PBC.

TABLE VI. Heisenberg chain with second-neighbor couplings. Spin-spin correlation at second neighbor $( N = \bar { 4 } 0 )$
<table><tr><td></td><td>SDP lower bound</td><td> $C ( 2 ) _ { \mathrm { D M R G } }$ </td><td>SDP upper bound</td></tr><tr><td>0.1</td><td>0.057 212 13</td><td>0.058 070 785</td><td>0.059 257 62</td></tr><tr><td>0.2</td><td>0.053 771 70</td><td>0.054 320 062 5</td><td>0.054 935 36</td></tr><tr><td>0.241 167</td><td>0.051 596 93</td><td>0.052 288 322 5</td><td>0.052 879 70</td></tr><tr><td>0.3</td><td>0.046 303 29</td><td>0.048 461 692 5</td><td>0.049 650 45</td></tr><tr><td>0.4</td><td>0.025 863 65</td><td>0.034 734 385</td><td>0.040 480 43</td></tr><tr><td>0.5</td><td>-0.001 754 65</td><td>0</td><td>0.001 730 68</td></tr><tr><td>0.6</td><td>-0.056 197 97</td><td>-0.038 166 275 2</td><td>-0.026 51573</td></tr><tr><td>0.7</td><td>-0.09611990</td><td>-0.0697203904</td><td>-0.05378431</td></tr><tr><td>0.8</td><td>-0.120415 65</td><td>-0.092 982 735 7</td><td>-0.074215 26</td></tr><tr><td>0.9</td><td>-0.13347897</td><td>-0.107 586145</td><td>-0.089 121 91</td></tr><tr><td>1.0</td><td>-0.13935193</td><td>-0.12083676</td><td>-0.099 890 24</td></tr><tr><td>1.5</td><td>-0.147 29411</td><td>-0.142 249 63</td><td>-0.127 796 54</td></tr><tr><td>2.0</td><td>-0.14801455</td><td>-0.145 78753</td><td>-0.13812159</td></tr></table>

TABLE VII. Lower and upper SDP bounds for the spin-spin correlator at distance i in the Heisenberg chain with secondneighbor couplings $( J _ { 2 } = 0 . 2$ and size $N = 4 0 )$
<table><tr><td>i</td><td>SDP lower bound</td><td> $C ( i ) _ { \mathrm { D M R G } }$ </td><td>SDP upper bound</td></tr><tr><td>1</td><td>-0.147 292 08</td><td>-0.147169 53</td><td>-0.147 060 27</td></tr><tr><td>2</td><td>0.053 771 70</td><td>0.054 320 06</td><td>0.054 935 36</td></tr><tr><td>3</td><td>-0.042 23742</td><td>-0.04150683</td><td>-0.04071656</td></tr><tr><td>4</td><td>0.026 979 55</td><td>0.027 881 65</td><td>0.028 752 45</td></tr><tr><td>5</td><td>- 0.026 082 22</td><td>-0.025 068 05</td><td>-0.023 910 77</td></tr><tr><td>6</td><td>0.018 280 35</td><td>0.019 605 74</td><td>0.020 977 05</td></tr><tr><td>7</td><td>-0.02014718</td><td>-0.01837402</td><td>-0.016 678 32</td></tr><tr><td>8</td><td>0.013 391 07</td><td>0.015 425 62</td><td>0.017 602 83</td></tr><tr><td>9</td><td>-0.017487 01</td><td>-0.014 807 68</td><td>-0.012353 76</td></tr><tr><td>10</td><td>0.010 148 56</td><td>0.012 973 3</td><td>0.015 979 31</td></tr><tr><td>11</td><td>-0.01610359</td><td>-0.01266906</td><td>-0.00949348</td></tr><tr><td>12</td><td>0.007 922 42</td><td>0.011 427 96</td><td>0.015 138 87</td></tr><tr><td>13</td><td>-0.01540711</td><td>-0.0113155</td><td>-0.00748512</td></tr><tr><td>14</td><td>0.006 278 37</td><td>0.010 431 21</td><td>0.014 763 72</td></tr><tr><td>15</td><td>-0.01513636</td><td>-0.010455</td><td>-0.005 99421</td></tr><tr><td>16</td><td>0.005 043 68</td><td>0.009 806 07</td><td>0.014713 82</td></tr><tr><td>17</td><td>-0.01518012</td><td>-0.00994131</td><td>-0.00490270</td></tr><tr><td>18</td><td>0.004146 41</td><td>0.009 460 65</td><td>0.01491181</td></tr><tr><td>19</td><td>-0.015 477 75</td><td>-0.009 700 28</td><td>-0.00413067</td></tr><tr><td>20</td><td>0.003 587 67</td><td>0.009 350 02</td><td>0.015 257 90</td></tr></table>

TABLE VIII. Lower and upper SDP bounds for the spin-spin correlator at distance i in the Heisenberg chain with secondneighbor couplings $( J _ { 2 } = 1 . 0$ and size $N = 4 0 )$
<table><tr><td>i</td><td>SDP lower bound</td><td> $C ( i ) _ { \mathrm { D M R G } }$ </td><td>SDP upper bound</td></tr><tr><td>1</td><td>-0.062 300 67</td><td>-0.041 353 8</td><td>-0.022 839 13</td></tr><tr><td>2</td><td>-0.139351 93</td><td>-0.12083676</td><td>-0.099 890 24</td></tr><tr><td>3</td><td>0.018 848 23</td><td>0.03311709</td><td>0.0542 14 66</td></tr><tr><td>4</td><td>0.009 716 64</td><td>0.036 230 02</td><td>0.057510 94</td></tr><tr><td>5</td><td>-0.06031966</td><td>-0.026703 36</td><td>-0.006 828 32</td></tr><tr><td>6</td><td>-0.053 381 24</td><td>-0.01955047</td><td>0.016 610 07</td></tr><tr><td>7</td><td>-0.003 905 55</td><td>0.018 607 28</td><td>0.051 693 53</td></tr><tr><td>8</td><td>-0.04111449</td><td>0.006 248 08</td><td>0.039 928 40</td></tr><tr><td>9</td><td>-0.056813 56</td><td>-0.01321554</td><td>0.021 037 63</td></tr><tr><td>10</td><td>-0.043 285 85</td><td>-0.001980 39</td><td>0.044 309 16</td></tr><tr><td>11</td><td>-0.03371714</td><td>0.009 059 63</td><td>0.049 366 74</td></tr><tr><td>12</td><td>-0.046 685 99</td><td>-0.00176414</td><td>0.039 434 88</td></tr><tr><td>13</td><td>-0.052 425 24</td><td>-0.005 963 66</td><td>0.039 493 83</td></tr><tr><td>14</td><td>-0.04496886</td><td>0.002 724 44</td><td>0.038 520 69</td></tr><tr><td>15</td><td>-0.049 450 07</td><td>0.003 891 08</td><td>0.041 930 50</td></tr><tr><td>16</td><td>-0.050420 92</td><td>-0.003 989 12</td><td>0.040 596 03</td></tr><tr><td>17</td><td>-0.042316503</td><td>-0.002 020 86</td><td>0.038 868 68</td></tr><tr><td>18</td><td>-0.053 580 65</td><td>0.003 957 04</td><td>0.050 372 95</td></tr><tr><td>19</td><td>-0.024 050 42</td><td>0.00 0760 97</td><td>0.020 543 56</td></tr><tr><td>20</td><td>-0.068 857 91</td><td>-0.00445211</td><td>0.054 991 98</td></tr></table>

In Table V we display SDP bounds on the first-neighbor correlation $C ( 1 ) = ( 1 / 4 ) \langle \sigma _ { i } ^ { x } \sigma _ { i + 1 } ^ { x } \rangle$ sandwiching the DMRG value (Fig. 4 in the main text).

In Table VI we display similarly SDP bounds on the second-neighbor correlation $C ( 2 ) = ( 1 / 4 ) \langle \sigma _ { i } ^ { x } \sigma _ { i + 2 } ^ { x } \rangle$ sandwiching the DMRG value (Fig. 5 in the main text).

TABLE IX. SDP lower bound on the energy of the squarelattice Heisenberg model as compared to quantum Monte Carlo results.
<table><tr><td>L</td><td> $E _ { \mathrm { S D P } }$ </td><td> $E _ { \mathrm { M C } }$ </td><td> $\frac { E _ { \mathrm { M C } } - E _ { \mathrm { S D P } } } { | E _ { \mathrm { M C } } | }$ </td></tr><tr><td>4</td><td>-0.703 050 78</td><td>-0.701 7777</td><td>0.001 8141</td></tr><tr><td>6</td><td>-0.68317181</td><td>-0.6788734</td><td>0.006 3317</td></tr><tr><td>8</td><td>-0.679 670 80</td><td>-0.673 4875</td><td>0.009 181 0</td></tr><tr><td>10</td><td>-0.680 030 93</td><td>-0.671 5494</td><td>0.012 629 8</td></tr></table>

TABLE X. SDP lower and upper bound for the spin correlations at maximum distance in the square-lattice Heisenberg model, sandwiching quantum Monte Carlo results.
<table><tr><td>L</td><td>SDP lower Bound</td><td> $C ( L / 2 , L / 2 ) _ { \mathrm { M C } }$ </td><td>SDP upper bound</td></tr><tr><td>4</td><td>0.052 276 66</td><td>0.059 872</td><td>0.065 192 77</td></tr><tr><td>6</td><td>0.026 268 31</td><td>0.050 856</td><td>0.063 145 57</td></tr><tr><td>8</td><td>0.001 999 76</td><td>0.045 867</td><td>0.070 060 21</td></tr></table>

We then provide the numerical data for the spin-spin correlation as a function of distance, for both $J _ { 2 } = 0 . 2$ (Table VII and Fig. 6) and $J _ { 2 } = 1 . 0$ (Table VIII and Fig. 7).

## APPENDIX F: SQUARE-LATTICE HEISENBERG MODEL

In this appendix, we provide numerical data on the square-lattice Heisenberg model with PBC. We compare the SDP bounds with quantum Monte Carlo results of Ref. [44]. In Table IX we provide data for the ground-state energy as a function of the system size $( N = L \times L$ with L 4, 6, 8, 10, Fig. 8).

In Table X we provide data on the spin correlation $C ( L / 2 , L / 2 )$ , namely, at maximal distance along the diagonal of the square lattice (Fig. 9). It is expected that this correlation remains nonzero in the thermodynamic limit, corresponding to antiferromagnetic long-range order in the ground state.

TABLE XI. Ground-state energy for the square-lattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model (L 6). Last column: relative difference between the best variational upper bound and the SDP lower bound.
<table><tr><td> $J _ { 2 }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td> $E _ { \mathrm { N N } }$ </td><td> $E _ { \mathrm { e x a c t } }$ </td><td> $\frac { E _ { \mathrm { e x a c t } } - E _ { \mathrm { S D P } } } { | E _ { \mathrm { e x a c t } } | }$ </td></tr><tr><td>0.2</td><td>-0.604468 54</td><td>-0.59895</td><td>-0.599 046</td><td>0.009 05</td></tr><tr><td>0.4</td><td>-0.537 631 82</td><td>-0.52936</td><td>-0.529745</td><td>0.014 89</td></tr><tr><td>0.45</td><td>-0.524 799 52</td><td>-0.51452</td><td></td><td>0.019 98</td></tr><tr><td>0.5</td><td>-0.51495867</td><td>-0.50185</td><td>-0.503810</td><td>0.022 13</td></tr><tr><td>0.55</td><td>-0.50999811</td><td>-0.49067</td><td>-0.495178</td><td>0.029 93</td></tr><tr><td>0.6</td><td>-0.513 398 92</td><td>-0.490 23</td><td>-0.493 239</td><td>0.040 87</td></tr><tr><td>0.8</td><td>-0.606 977 86</td><td>-0.58590</td><td>-0.586487</td><td>0.034 95</td></tr><tr><td>1.0</td><td>-0.73517835</td><td>-0.71351</td><td>-0.714360</td><td>0.029 14</td></tr></table>

![](images/15080b8389d45b7d3c4714e6e1965f301aecab5a00e1c5ba64688024630481e9.jpg)  
FIG. 13. Energy lower bounds for the 2D $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square with L 6 (data in Table XI).

TABLE XII. Energy lower bounds for the square-lattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model $( L = 8 )$ . Last column: relative difference between the best variational upper bound and the SDP lower bound.
<table><tr><td> $J _ { 2 }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td> $E _ { \mathrm { V M C } }$ </td><td> $E _ { \mathrm { D M R G } }$ </td><td> $\frac { E _ { \mathrm { v a r } } - E _ { \mathrm { S D P } } } { | E _ { \mathrm { v a r } } | }$ </td></tr><tr><td>0.2</td><td>-0.602 842 36</td><td rowspan="4">-0.525 56 -0.51140</td><td></td><td></td></tr><tr><td>0.4</td><td>-0.536 822 83</td><td>-0.5262</td><td>0.020 19</td></tr><tr><td>0.45</td><td>-0.523 911 12</td><td>-0.5116</td><td>0.024 06</td></tr><tr><td>0.5</td><td>-0.513 989 56 -0.499 06</td><td>-0.4992</td><td>0.029 63</td></tr><tr><td>0.55</td><td>-0.508 991 92</td><td>-0.48894</td><td>-0.4891</td><td>0.040 67</td></tr><tr><td>0.6</td><td>-0.511 828 20</td><td></td><td></td><td></td></tr><tr><td>0.8</td><td>-0.602 211 75</td><td></td><td></td><td></td></tr><tr><td>1.0</td><td>-0.72821272</td><td></td><td></td><td></td></tr><tr><td></td><td></td><td></td><td></td><td></td></tr></table>

## APPENDIX G: SQUARE-LATTICE $J _ { 1 } { \cdot } J _ { 2 }$ HEISENBERG MODEL

In this appendix, we provide numeral data regarding the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square lattice (size $N =$ $L \times L$ and PBC), as discussed in Sec. IV E in the main text.

## 1. Ground-state energy

We first present data for the ground-state energy, as compared with various variational methods employed in previous works in the literature.

![](images/645cbf62adbbf75ecbbbe95ee8ce2d148b8c3c4738e0a08c832801a022cf3ef4.jpg)  
FIG. 14. Energy lower bounds for the square-lattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model with L <sub>¼</sub> 8 (data in Table XII).

TABLE XIII. Energy lower bound (SDP) and upper bounds (NN and DMRG) for the square-lattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model $( L = 1 0 )$ . Last column: relative difference between the best variational upper bound and the SDP lower bound.
<table><tr><td> $J _ { 2 }$ </td><td> $E _ { \mathrm { S D P } }$ </td><td> $E _ { \mathrm { N N } }$ </td><td> $E _ { \mathrm { D M R G } }$ </td><td> $\frac { E _ { \mathrm { v a r } } - E _ { \mathrm { S D P } } } { | E _ { \mathrm { v a r } } | }$ </td></tr><tr><td></td><td>-0.603 083 01</td><td>-0.59275</td><td></td><td></td></tr><tr><td>0.2 0.4</td><td>-0.537 471 36</td><td>-0.523 71</td><td>-0.5253</td><td>0.017 43 0.023 17</td></tr><tr><td>0.45</td><td>-0.524 642 06</td><td>-0.50905</td><td>-0.5110</td><td>0.026 70</td></tr><tr><td>0.5</td><td>-0.514 628 02</td><td>-0.49516</td><td>-0.4988</td><td>0.03173</td></tr><tr><td>0.55</td><td>-0.509 309 24</td><td>-0.48277</td><td>-0.4880</td><td>0.043 67</td></tr><tr><td>0.6</td><td>-0.511360 63</td><td>-0.47604</td><td></td><td>0.07420</td></tr><tr><td>0.8</td><td>-0.599 452 83</td><td>-0.573 83</td><td></td><td>0.044 65</td></tr><tr><td>1.0</td><td>-0.724 752 48</td><td>-0.69636</td><td></td><td>0.04077</td></tr></table>

TABLE XIV. Bounds for the correlations $C ( 0 , 1 )$ of the squarelattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model (L <sub>¼</sub> 10).
<table><tr><td> $J _ { 2 }$ </td><td>min C(0, 1)</td><td>max C(0,1)</td></tr><tr><td>0.2</td><td>-0.11333849</td><td>-0.10800495</td></tr><tr><td>0.4</td><td>-0.113 248 85</td><td>-0.093 950 90</td></tr><tr><td>0.45</td><td>-0.11296774</td><td>-0.08486804</td></tr><tr><td>0.5</td><td>-0.11249860</td><td>-0.069 102 28</td></tr><tr><td>0.55</td><td>-0.111 752 23</td><td>-0.043 795 25</td></tr><tr><td>0.6</td><td>-0.109 790 21</td><td>-0.017 890 49</td></tr><tr><td>0.8</td><td>-0.050 652 73</td><td>-0.00391276</td></tr><tr><td>1.0</td><td>-0.03156633</td><td>-0.000 559 23</td></tr></table>

TABLE XV. Bounds for the correlations Cð1; 1Þ of the squarelattice $J _ { 1 } { - } J _ { 2 }$ Heisenberg model $( L = 1 0 )$
<table><tr><td> $J _ { 2 }$ </td><td>min C(0, 1)</td><td>max C(0,1)</td></tr><tr><td>0.2</td><td>0.046 066 43</td><td>0.070 957 33</td></tr><tr><td>0.4</td><td>0.016 664 75</td><td>0.064 909 64</td></tr><tr><td>0.45</td><td>0.000 058 61</td><td>0.062 502 39</td></tr><tr><td>0.5</td><td>-0.026 84876</td><td>0.059 943 87</td></tr><tr><td>0.55</td><td>-0.066 666 21</td><td>0.056 891 95</td></tr><tr><td>0.6</td><td>-0.10979021</td><td>-0.01789049</td></tr><tr><td>0.8</td><td>-0.050 652 73</td><td>-0.003 91276</td></tr><tr><td>1.0</td><td>-0.03156633</td><td>-0.000 559 23</td></tr></table>

In Table XI we present data for $L = 6 .$ We compare the SDP lower bound with neural network (NN) ansatz wave functions [50] and exact results [73]. The same data are plotted in Fig. 13.

In Table XII we present data for $L = 8$ . We compare the SDP lower bound with variational Monte Carlo (VMC) methods on ansatz wave functions and DMRG computations [49]. The same data are plotted in Fig. 14.

In Table XIII we provide numerical data for Fig. 10 in the main text, namely, ground-state energy for $L = 1 0$ for SDP, NN, and DMRG methods.

## 2. First- and second-neighbor spin-spin correlations

We finally provide SDP bounds for first- and secondneighbor spin-spin correlations as a function of the secondneighbor coupling $J _ { 2 } ,$ , for a system of size $L = 1 0$ . Data are displayed in Table XIV (corresponding to Fig. 11 in the main text) and Table XV (corresponding to Fig. 12 in the main text), respectively.

## APPENDIX H: IMPLEMENTATION DETAILS

All experiments were performed with one CPU core and 128G memory. In practice, we solve the dual problem of the SDP Eq. (B2) (i.e., the sum-of-Hermitian-squares problem) since it contains fewer linear constraints and so can be solved more efficiently. We rely on the Julia package QMBCertify to create the optimization model and employ Mosek 10.0 as an underlying SDP solver. For the 1D model with N <sub>¼</sub> 40, 100, it takes around 3.3 and 12 h to generate a data point, respectively; for the 2D model model with $L = 6 , 8 , 1 0 .$ , it takes around 1.8, 9.7, and 21 h to generate a data point, respectively.

[1] S. Sachdev, Quantum Phase Transitions (Cambridge University Press, Cambridge, England, 2011).

[2] D. Wu, R. Rossi, F. Vicentini, N. Astrakhantsev, F. Becca, X. Cao, J. Carrasquilla, F. Ferrari, A. Georges, M. Hibat-Allah et al., Variational benchmarks for quantum manybody problems, arXiv:2302.04919.

[3] B.-X. Zheng, C.-M. Chung, P. Corboz, G. Ehlers, M.-P. Qin, R. M. Noack, H. Shi, S. R. White, S. Zhang, and G. K.-L. Chan, Stripe order in the underdoped region of the twodimensional Hubbard model, Science 358, 1155 (2017).

[4] M. Nakata, H. Nakatsuji, M. Ehara, M. Fukuda, K. Nakata, and K. Fujisawa, Variational calculations of fermion second-order reduced density matrices by semidefinite programming algorithm, J. Chem. Phys. 114, 8282 (2001).

[5] D. A. Mazziotti and R. M. Erdahl, Uncertainty relations and reduced density matrices: Mapping many-body quantum mechanics onto four particles, Phys. Rev. A 63, 042113 (2001).

[6] T. Barthel and R. Hübener, Solving condensed-matter ground-state problems by semidefinite relaxations, Phys. Rev. Lett. 108, 200404 (2012).

[7] T. Baumgratz and M. B. Plenio, Lower bounds for ground states of condensed matter systems, New J. Phys. 14, 023027 (2012).

[8] M. Navascu´es, S. Pironio, and A. Acín, A convergent hierarchy of semidefinite programs characterizing the set of quantum correlations, New J. Phys. 10, 073013 (2008).

[9] S. Pironio, M. Navascu´es, and A. Acín, Convergent relaxations of polynomial optimization problems with noncommuting variables, SIAM J. Optim. 20, 2157 (2010).

[10] J. Helton and S. McCullough, A positivstellensatz for noncommutative polynomials, Trans. Am. Math. Soc. 356, 3721 (2004).

[11] A. C. Doherty, Y.-C. Liang, B. Toner, and S. Wehner, The quantum moment problem and bounds on entangled multiprover games, in Proceedings of the 2008 IEEE 23rd Annual Conference on Computational Complexity (CCC ’08) (IEEE Computer Society, College Park, MD, 2008), pp. 199–210.

[12] X. Han, Quantum many-body bootstrap, arXiv:2006.06002.

[13] S. R. White, Density matrix formulation for quantum renormalization groups, Phys. Rev. Lett. 69, 2863 (1992).

[14] U. Schollwöck, The density-matrix renormalization group, Rev. Mod. Phys. 77, 259 (2005).

[15] S. Östlund and S. Rommer, Thermodynamic limit of density matrix renormalization, Phys. Rev. Lett. 75, 3537 (1995).

[16] U. Schollwöck, in January 2011 Special Issue, The densitymatrix renormalization group in the age of matrix product states, Ann. Phys. (Amsterdam) 326, 96 (2011).

[17] F. Verstraete, V. Murg, and J. Cirac, Matrix product states, projected entangled pair states, and variational renormalization group methods for quantum spin systems, Adv. Phys. 57, 143 (2008).

[18] J. I. Cirac, D. P´erez-García, N. Schuch, and F. Verstraete, Matrix product states and projected entangled pair states: Concepts, symmetries, theorems, Rev. Mod. Phys. 93, 045003 (2021).

[19] R. Orús, A practical introduction to tensor networks: Matrix product states and projected entangled pair states, Ann. Phys. (Amsterdam) 349, 117 (2014).

[20] G. Vidal, Classical simulation of infinite-size quantum lattice systems in one spatial dimension, Phys. Rev. Lett. 98, 070201 (2007).

[21] G. Vidal, Entanglement renormalization, Phys. Rev. Lett. 99, 220405 (2007).

[22] G. Evenbly and G. Vidal, Algorithms for entanglement renormalization: Boundaries, impurities and interfaces, J. Stat. Phys. 157, 931 (2014).

[23] S. Liang, B. Doucot, and P. W. Anderson, Some new variational resonating-valence-bond-type wave functions for the spin-<sup>1</sup> antiferromagnetic Heisenberg model on a square lattice, Phys. Rev. Lett. 61, 365 (1988).

[24] G. Carleo and M. Troyer, Solving the quantum many-body problem with artificial neural networks, Science 355, 602 (2017).

[25] F. Mezzacapo, N. Schuch, M. Boninsegni, and J. I. Cirac, Ground-state properties of quantum many-body systems: Entangled-plaquette states and variational monte carlo, New J. Phys. 11, 083026 (2009).

[26] H. J. Changlani, J. M. Kinder, C. J. Umrigar, and G. K.-L. Chan, Approximating strongly correlated wavefunctions with correlator product states, Phys. Rev. B 80, 245116 (2009).

[27] J. Thibaut, T. Roscilde, and F. Mezzacapo, Long-range entangled-plaquette states for critical and frustrated quantum systems on a lattice, Phys. Rev. B 100, 155148 (2019).

[28] M. Levin and X.-G. Wen, Detecting topological order in a ground state wave function, Phys. Rev. Lett. 96, 110405 (2006).

[29] X.-G. Wen, Colloquium: Zoo of quantum-topological phases of matter, Rev. Mod. Phys. 89, 041004 (2017).

[30] Z. Landau, U. Vazirani, and T. Vidick, A polynomial time algorithm for the ground state of one-dimensional gapped local Hamiltonians, Nat. Phys. 11, 566 (2015).

[31] N. Schuch, M. M. Wolf, F. Verstraete, and J. I. Cirac, Computational complexity of projected entangled pair states, Phys. Rev. Lett. 98, 140506 (2007).

[32] Note that $\mathcal { M } _ { Q }$ forms a convex set: This property follows directly from the convexity of the set of quantum density matrices.

[33] Y.-K. Liu, M. Christandl, and F. Verstraete, Quantum computational complexity of the n-representability problem: QMA complete, Phys. Rev. Lett. 98, 110503 (2007).

[34] P. W. Anderson, Limits on the energy of the antiferromagnetic ground state, Phys. Rev. 83, 1260 (1951).

[35] W. Slofstra, The set of quantum correlations is not closed, Forum Math. Pi 7, e1 (2019).

[36] X. Han, S. A. Hartnoll, and J. Kruthoff, Bootstrapping matrix quantum mechanics, Phys. Rev. Lett. 125, 041601 (2020).

[37] J. B. Lasserre, Global optimization with polynomials and the problem of moments, SIAM J. Optim. 11, 796 (2001).

[38] See Jie Wang, QMBCertify version 0.1.0 (2023), https:// github.com/wangjie212/QMBCertify; See also Benoît Legat and Jacopo Surace, CondensedMatterSOS.jl, v0.1.0 (2024), https://github.com/blegat/CondensedMatterSOS.jl for other related codes.

[39] J. Wang, A more efficient reformulation of complex SDP as real SDP, arXiv:2307.11599.

[40] T. Giamarchi, Quantum Physics in One Dimension (Oxford University Press, New York, 2003).

[41] A. Haim, R. Kueng, and G. Refael, Variational-correlations approach to quantum many-body problems, arXiv:2001 .06510.

[42] S. R. White and I. Affleck, Dimerization and incommensurate spiral spin correlations in the zigzag spin chain: Analogies to the Kondo lattice, Phys. Rev. B 54, 9862 (1996).

[43] C. K. Majumdar and D. K. Ghosh, On next-nearestneighbor interaction in linear chain. I, J. Math. Phys. (N.Y.) 10, 1388 (1969).

[44] A. W. Sandvik, Finite-size scaling of the ground-state parameters of the two-dimensional Heisenberg model, Phys. Rev. B 56, 11678 (1997).

[45] M. E. Zhitomirsky and K. Ueda, Valence-bond crystal phase of a frustrated spin-1=2 square-lattice antiferromagnet, Phys. Rev. B 54, 9007 (1996).

[46] L. Capriotti and S. Sorella, Spontaneous plaquette dimerization in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model, Phys. Rev. Lett. 84, 3173 (2000).

[47] H.-C. Jiang, H. Yao, and L. Balents, Spin liquid ground state of the spin-<sup>1</sup> square $J _ { 1 } { - } J _ { 2 }$ Heisenberg model, Phys. Rev. B 86, 024424 (2012).

[48] L. Wang, D. Poilblanc, Z.-C. Gu, X.-G. Wen, and F. Verstraete, Constructing a gapless spin-liquid state for the spin-1=2 $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on a square lattice, Phys. Rev. Lett. 111, 037202 (2013).

[49] S.-S. Gong, W. Zhu, D. N. Sheng, O. I. Motrunich, and M. P. A. Fisher, Plaquette ordered phase and quantum phase diagram in the spin-<sup>1</sup><sub>2</sub> $J _ { 1 } { - } J _ { 2 }$ square Heisenberg model, Phys. Rev. Lett. 113, 027201 (2014).

[50] K. Choo, T. Neupert, and G. Carleo, Two-dimensional frustrated $J _ { 1 } { - } J _ { 2 }$ model studied with neural network quantum states, Phys. Rev. B 100, 125124 (2019).

[51] L. Wang and A. W. Sandvik, Critical level crossings and gapless spin liquid in the square-lattice spin-1=2 $J _ { 1 } { - } J _ { 2 }$ Heisenberg antiferromagnet, Phys. Rev. Lett. 121, 107202 (2018).

[52] Y. Nomura and M. Imada, Dirac-type nodal spin liquid revealed by refined quantum many-body solver using neural-network wave function, correlation ratio, and level spectroscopy, Phys. Rev. X 11, 031034 (2021).

[53] F. Ferrari and F. Becca, Gapless spin liquid and valencebond solid in the $J _ { 1 } { - } J _ { 2 }$ Heisenberg model on the square lattice: Insights from singlet and triplet excitations, Phys. Rev. B 102, 014417 (2020).

[54] W.-Y. Liu, S.-S. Gong, Y.-B. Li, D. Poilblanc, W.-Q. Chen, and Z.-C. Gu, Gapless quantum spin liquid and global phase diagram of the spin-1=2 $J _ { 1 } { - } J _ { 2 }$ square antiferromagnetic Heisenberg model, Sci. Bull. 67, 1034 (2022).

[55] M. Cho, B. Gabai, Y.-H. Lin, V. A. Rodriguez, J. Sandor, and X. Yin, Bootstrapping the Ising model on the lattice, arXiv:2206.12538.

[56] B. Requena, G. Muñoz Gil, M. Lewenstein, V. Dunjko, and J. Tura, Certificates ofquantum many-body properties assisted by machine learning, Phys. Rev. Res. 5, 013097 (2023).

[57] H. Fawzi, O. Fawzi, and S. O. Scalet, Certified algorithms for equilibrium states of local quantum Hamiltonians, arXiv:2311.18706.

[58] M. Araújo, I. Klep, T. V´ertesi, A. J. P. Garner, and M. Navascues, Karush-Kuhn-Tucker conditions for noncommutative optimization problems, arXiv:2311.18707.

[59] H. Fawzi, O. Fawzi, and S. O. Scalet, Entropy constraints for ground energy optimization, arXiv:2305.06855.

[60] I. Kull, N. Schuch, B. Dive, and M. Navascu´es, Lower bounding ground-state energies of local Hamiltonians through the renormalization group, Phys. Rev. X 14, 021008 (2024).

[61] V. Magron, X. Allamigeon, S. Gaubert, and B. Werner, Formal proofs for nonlinear optimization, J. Formaliz. Reason. 8, 1 (2015).

[62] K. Cafuta, I. Klep, and J. Povh, Rational sums ofHermitian squares of free noncommutative polynomials, Ars Math. Contemp. 9, 243 (2015).

[63] J. Wang and L. Hu, Solving low-rank semidefinite programs via manifold optimization, arXiv:2303.01722.

[64] K. F. Pál and T. V´ertesi, Quantum bounds on Bell inequalities, Phys. Rev. A 79, 022120 (2009).

[65] J. B. Lasserre, Convergent SDP-relaxations in polynomial optimization with sparsity, SIAM J. Optim. 17, 822 (2006).

[66] I. Klep, V. Magron, and J. Povh, Sparse noncommutative polynomial optimization, Math. Program., 193, 789 (2021).

[67] J. Wang, V. Magron, and J.-B. Lasserre, TSSOS: A moment-SOS hierarchy that exploits term sparsity, SIAM J. Optim. 31, 30 (2021).

[68] J. Wang and V. Magron, Exploiting term sparsity in noncommutative polynomial optimization, Comput. Optim. Applic. 80, 483 (2021).

[69] V. Magron and J. Wang, Sparse Polynomial Optimization: Theory and Practice (World Scientific, Singapore, 2023).

[70] J. Lofberg, Pre-and post-processing sum-of-squares programs in practice, IEEE Trans. Autom. Control 54, 1007 (2009).

[71] T. Hrga, I. Klep, and J. Povh, Certifying optimality of Bell inequality violations: Noncommutative polynomial optimization through semidefinite programming and local optimization, SIAM J. Optim. 34, 1341 (2024).

[72] C. Riener, T. Theobald, L. J. Andr´en, and J. B. Lasserre, Exploiting symmetries in SDP-relaxations for polynomial optimization, Math. Oper. Res. 38, 122 (2013).

[73] H. J. Schulz, T. A. L. Ziman, and D. Poilblanc, Magnetic order and disorder in the frustrated quantum Heisenberg antiferromagnet in two dimensions, J. Phys. I (France) 6, 675 (1996).