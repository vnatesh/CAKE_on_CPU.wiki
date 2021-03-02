Welcome to the CAKE_on_CPU wiki!

1. [Overview](#overview)
2. [Goto-BLAS Matrix Multiplication](#Goto)
3. [CAKE Matrix Multiplication](#cake)
    1. [Constant-bandwidth Shape Blocks](#cake.CBS)
    2. [CPU Cache Block Sizing](#cake.Block)
4. [Installation](#installation)
5. [Usage](#usage)
    1. [C/C++ Library](#usage.C)
    2. [PyTorch Library](#usage.PyTorch)
6. [References](#ref)



<a name=overview></a>
## Overview

This repository contains a CPU implementation of the CAKE algorithm for constant-bandwidth matrix-matrix multiplication (MMM). Scheduling of MMM computation blocks is performed using Constant-bandwidth Shape (CBS) blocks that are sized to the available computational resources. This wiki provides an overview of popular MMM algorithms for CPUs followed by a discussion of the CAKE algorithm. We also provide installation instructions and usage notes for running CAKE using the C/C++ API for GEMM operations, or PyTorch for running GEMM-based DNN layers.  


<a name=Goto></a>
## Goto-BLAS Matrix Multiplication

<p align = "center">
<img  src="https://github.com/vnatesh/CAKE_on_CPU/blob/main/images/goto.png" width="300">
</p>

GotoBLAS is the most popular algorithm for matrix multiplication on CPUs and is used in the Intel MKL and oneDNN libraries. While CPU performance improves faster relative to memory performance, GotoBLAS was developed at a time when memory and CPU speeds were less diverged. GotoBLAS attempts to reuse data (A, B, or C) optimally at different cache levels of the CPU to overlap memory movements with computation such that the cost of the MMM is dependent only on the computation cost. However, GotoBLAS ends up performing an excessive number of expensive DRAM accesses. In addition, as the number of cores we want to use increases, Goto's algorithm requires higher DRAM bandwidth. 

GotoBLAS works as follows. Consider a simple blocked matrix-matrix multiplication C = A\*B where A is MxK, B is KxN, and C is MxN. A block is considered to reside at a particular memory level if it is reused for multiple computations at that level. Alternatively, a block is considered to stream through a particular memory level if is used once for compute, then evicted. As shown in Figure 1, Goto's algorithm partitions C into column blocks of size m x nc. Each m x nc block of C is computed as a sequence of rank-kc updates where m x kc column blocks of A are multiplied with kc x nc row blocks of B and accumulated along the K dimension. The third loop in Figure 1 demonstrates a single rank-kc update. Here, the column block of C resides in main memory and the row block of B resides in the L3 cache. The column block of A is partitioned into square mc x kc blocks (mc = kc). If each core has its own L2 cache, each core may operate on its own mc x kc block, allowing several mc x nc blocks to be computed in parallel. The kc x nc row block of B is further partitioned into kc x nr column blocks that reside in the L1 cache of each core. Within each core, the mc x kc  L2 block of A is partitioned into mr x kc row blocks. Finally, each mr x kc row block of A is streamed to the SIMD registers where it multiplies with a kc x nr column block of B. Once completed, the mr x nr result block of C is streamed to main memory. 

We seek to analyze GotoBLAS in terms of IO-compute balance and the ability to scale with multiple cores. Each m x nc column block of C must be divided into blocks of size p\*mc x nc that can be computed with p cores. Similarly, each m x kc block of A is divided into blocks of size p\*mc x kc. The total IO required to compute a p*mc x nc block of C is the sum of A,B, and C IO components.

![f1]

As indicated earlier, Goto's algorithm can compute multiple mc x nc blocks in parallel using multiple cores. Assume a single core computes an mr x nr result tile in 1 cycle, amounting to mr\*kc\*nr multiply-accumulate (MAC) operations per cycle. The total number of MAC operations needed to compute an mc x nc result block is mc\*kc\*nc. If we ignore communication costs and use p cores, the compute time for a p\*mc x nc result block is:

![f2]

Given the compute time and total IO, the memory bandwidth required to compute a p\*mc x nc block is:

![f3]

[f1]: http://chart.apis.google.com/chart?cht=tx&chl=IO_{A}=p\cdot{mc}\cdot{kc}\\\IO_{B}=kc\cdot{nc}\\\IO_{C}=p\cdot{mc}\cdot{nc}\\\IO_{total}=IO_{A}%2BIO_{B}%2BIO_{C} 
[f2]: http://chart.apis.google.com/chart?cht=tx&chl=t_{comp}=\frac{mc\cdot{kc}\cdot{nc}}{mr\cdot{kc}\cdot{nr}}=\frac{mc\cdot{nc}}{mr\cdot{nr}}
[f3]: http://chart.apis.google.com/chart?cht=tx&chl=bw_{Goto}=\frac{IO_{total}}{t_{comp}}\\\bw_{Goto}=(1%2Bp%2Bp\cdot{\frac{kc}{nc}})\cdot{mr\cdot{nr}}

Note that by the analysis above, if we wish to increase the number of cores by a factor of p, Goto's algorithm also requires increasing memory bandwidth by a factor of p. If peak DRAM bandwidth of the system is low and we increase the number of cores, Goto's algorithm will exhibit reduced performance since we cannot increase DRAM bandwidth proportionally to maintain IO-compute balance.  

<a name=cake></a>
## CAKE Matrix Multiplication


<p align = "center">
<img  src="https://github.com/vnatesh/CAKE_on_CPU/blob/main/images/cake_cpu.png" width="350">
</p>

CAKE employs a novel scheduling method based on partitioning the MMM computation into constant-bandwidth shape (CBS) blocks. CBS blocks provide a means of making increased use of available computing power without requiring a comparable increase in I/O bandwidth with external DRAM. A CBS block is a 3D rectangular prism where a point in the block volume represents a single MAC operation in the MMM computation space. The CBS block is defined by three perpendicular bounding surfaces, each representing a 2D block of input A, input B, or partial result C. The combined area of these three surfaces is the total IO required for the CBS computation. We hereby refer to the A, B, and C surfaces as IO components.

Figure 2 shows each loop of the CAKE algorithm for MMM. The final 3 boxes of the figure are identical to that of Goto's algorithm. However, the major difference is the scheduling of blocks shown in the first 2 boxes. The first box shows that computing a result block of C entails accumulating multiple CBS computations in the K dimension. Notably, each CBS block in the K dimension reuses the same partial result component. This allows us to reuse the partial result component C multiple times in local memory, while retrieving only the A and B components from DRAM for each CBS computation. We compute the remaining result blocks in the M then N dimensions by applying the K-first CBS computation schedule to each block. 

The second box of Figure 2 shows the computation of a single CBS block. CBS blocks are shaped such that we can make use of increased computing power without requiring a comparable increase in DRAM bandwidth. Specifically, when increasing the number of cores by a factor of x, we grow the CBS block in the M and N dimensions by a factor of x. Note that in CAKE, nc depends on number of cores used whereas in Goto's algorithm, nc is always maximized such that the largest possible kc x nc block of B can be reused in the L3 cache. The factor alpha on nc, with a ≥ 1, is set based on the L2 and L3 cache sizes and peak DRAM bandwidth available. Assume we have p cores. Each core stores a square mc x kc block of A in its L2 cache (mc = kc). Meanwhile, a kc x nc block of B is streamed from the L3 cache to each core similar to Goto's algorithm. The p mc x nc result blocks produced by each core are reused in the L3 cache for the next CBS computation. For more details on the CAKE algorithm, please see https://github.com/vnatesh/CAKE/wiki.

We seek compare CAKE to Goto in terms of DRAM bandwidth required. As mentioned earlier, the total IO for a single CBS block is made up of A and B components:

![f4]

Under the same assumptions used in the Goto algorithm analysis, the compute time for a p\*mc x nc result block is:

![f5]

Given the compute time and total IO, the memory bandwidth required to compute a p\*mc x nc block using CAKE is:

![f6]

The required DRAM bandwidth for CAKE is at most 2\*mr\*nr (alpha = 1). Thus, the required bandwidth for Goto's algorithm is at least a factor of p/2 greater than that of CAKE. 

 
[f4]: http://chart.apis.google.com/chart?cht=tx&chl=IO_{A}=p\cdot{mc}\cdot{kc}\\\IO_{B}={\alpha}\cdot{p}\cdot{mc}\cdot{kc}\\\IO_{total}=IO_{A}%2BIO_{B}
[f5]: http://chart.apis.google.com/chart?cht=tx&chl=t_{comp}=\frac{mc\cdot{kc}\cdot{nc}}{mr\cdot{kc}\cdot{nr}}=\frac{mc\cdot{nc}}{mr\cdot{nr}}
[f6]: http://chart.apis.google.com/chart?cht=tx&chl=bw_{cake}=\frac{IO_{total}}{t_{comp}}=\frac{p\cdot{mc}\cdot{kc}(1%2B\alpha)}{{{mc}\cdot{nc}}}\cdot{mr}\cdot{nr}\\\bw_{cake}=\frac{1%2B\alpha}{\alpha}\cdot{mr\cdot{nr}}



CBSs are sized to meet on-chip computing bandwidth and off-chip memory bandwidth. Hence, when either on-chip computing bandwidth or off-chip memory bandwidth changes, we have several choices for shaping and sizing the CBS. Consider an architecture with a single computing pod of s\*s processing engines arranged in an \(s x s\) orientation. The CBS shape is (a\*s tiles) x (s tiles) x (s tiles), for some unit-less constant a > 1. The data and weight surfaces of the CBS represent the IO required for CBS computation and are defined as follows:   

<pre>IO<sub>data</sub> = s*a*s = a*s<sup>2</sup> tiles, for some a > 1 

IO<sub>weight</sub> = s*s = s<sup>2</sup> tiles </pre>  

Since each of the s\*s processing engines in the pod runs in parallel, the compute time for the CBS is the number of cycles a single processing engine takes to multiply a\*s data tiles with a weight tile. Assuming PEs can perform tile multiplication with a throughput of 1 tile/cycle and communication cost is zero, the number of cycles to compute the CBS is:

<pre>COMP_t = a* (s tiles) * (1 cycle/tile) 
      = a*s cycles </pre> 

The on-chip memory bandwidth required can be computed as:

<pre>BW<sub>on_chip</sub> = (IO<sub>data</sub> + IO<sub>weight</sub>) / COMP_t 
            = (a*s<sup>2</sup> + s<sup>2</sup>) / a*s  
            = [(a + 1)/a]*s tiles/cycle </pre>


Note that the required on-chip memory bandwidth for data tiles is IO<sub>data</sub> / COMP_t = s tiles/cycle. Meanwhile, the on-chip memory bandwidth for weight tiles is IO<sub>weight</sub> / COMP_t = s/a tiles/cycle. When a is large, data bandwidth requirements take a larger share of total on-chip bw requirements. We parametrize off-chip memory bandwidth in terms of on-chip data bandwidth s tiles/cycle and a unitless constant R > 1. In order to complete the CBS computation, the off-chip memory bandwidth must be greater than s to accommodate both data and weight IO. R then represents the factor by which to increase off-chip memory bw above the baseline on-chip data bw requirement of s tiles/cycle. 

<pre>BW_off_chip = R*s tiles/cycle</pre>

To have BW<sub>on_chip</sub> ≤ BW_off_chip, we need a ≥ 1/\(R \- 1\). In addition, since a > 1, we need 1 < R ≤ 2. The required on-chip memory size is: 

<pre>SZ<sub>on_chip</sub> ≥ a*s<sup>2</sup> + s<sup>2</sup> 
            = (a + 1)*s<sup>2</sup> </pre>

When we increase the number of computing pods by a factor of p, we have several options for increasing the on-chip memory size to accommodate increased compute capacity. Assume we increase on-chip memory by increasing the CBS size in the N and M dimensions. Our CBS now has a shape p*a*s x p*s x s. We can compute the IO, compute time, and bandwidth and memory sizing requirements as follows:

<pre>IO<sub>data</sub> = s*p*a*s = p*a*s<sup>2</sup>, for some a > 1 

IO<sub>weight</sub> = p*s*s = p*s<sup>2</sup> 

COMP_t = p*a*s
 
BW<sub>on_chip</sub> = (IO<sub>data</sub> + IO<sub>weight</sub>) / COMP_t 
           = (p*a*s<sup>2</sup> + p*s<sup>2</sup>) / p*a*s 
           = [(a + 1)/a]*s</pre>  

Note that the on-chip memory bandwidth requirement for p pods is the same as the single-pod case. To have BW<sub>on_chip</sub> ≤ BW_off_chip, we need a ≥ 1/\(R \- 1\). By this analysis, when we increase compute capacity by a factor of p, the on-chip memory bandwidth required can be kept constant as long as we increase the CBS size in the N and M dimensions by a factor of p. Thus, the required on-chip memory size also increases by a factor of p: 

<pre>SZ<sub>on_chip</sub> ≥ p*a*s<sup>2</sup> + p*s<sup>2</sup> 
           = p*(a + 1)*s<sup>2</sup> </pre> 
 
Increasing the CBS p-fold in the M and N dimensions when compute capacity increases p-fold allows us to achieve high processor utilization while keeping bandwidth requirements constant. However, if the off-chip bandwidth available changes, the on-chip memory size required for high processor utilization also changes. Let the total number of PEs used in the architecture be denoted by the variable C. Assume that C ≤ p\*s<sup>2</sup> i.e. it is bounded by the total number of PEs available. The on-chip memory size requirement can be expressed as follows:

<pre>SZ<sub>on_chip</sub> ≥ C * (a + 1) 
           = C * [R / (R-1)]
 =>    <b> C ≤  [(R-1) / R] * SZ<sub>on_chip</sub> </b>       
</pre> 

Figure 1 displays the tradeoff between off-chip bandwidth and on-chip memory size given an architecture of 64 PEs we want to utilize. 

<p align = "center">
<img  src="https://github.com/vnatesh/maestro/blob/master/images/sr_sz_vs_dram_bw.png" width="400">
</p>

Figure 1 shows that when off-chip memory bandwidth available is decreased beyond a certain point, the amount of on-chip memory required to effectively utilize all the processing engines increases much faster. When R = 2, the on-chip memory size is 128 tiles. When R is decreased by 67% to 1.333, the on-chip memory size doubles to 256 tiles. However, when R is decreased only slightly more from 1.333 to 1.143, on-chip memory size increases by a factor of 4 to 512 tiles. Thus, one should increase off-chip memory bandwidth by increasing R to keep on-chip memory cost low while fully utilizing all processing engines. In practice, high off-chip memory bandwidth can be achieved by vertically stacking memory and logic and using high-bandwidth through-silicon vias (TSV) for data movement between processing and memory. The CBS simulator allows one to vary off-chip memory bandwidth to explore such architectural decisions.

For a fixed number of processing elements C, the choice of the pod size s does not affect the on-chip memory size for weight and data components or the size of the H-tree. 

<pre>IO<sub>data</sub> = p*a*s<sup>2</sup>
     = a*C tiles

IO<sub>weight</sub> = p*s<sup>2</sup>
    = C tiles</pre> 

However, the choice of s does affect the size of the partial result component of the CBS. Since partial results are buffered and accumulated in the ABs, the value of s affects the on-chip AB buffer size (IO<sub>partial</sub>).

<pre>IO<sub>partial</sub> = p*s*p*a*s 	  
     = p*a*C         
     = a * (C<sup>2</sup> / s<sup>2</sup>) tiles</pre> 

The partial result component is the largest IO surface of the CBS. When s = 1, the required AB buffer size is at a maximum and takes up a majority of the total on-chip memory. On-chip memory is expensive and large AB buffers may not be feasible. However, a partial result tile need only be accumulated with another partial result tile within an AB exactly once per CBS. We can reduce the buffer size to a single tile for each AB in the following way. Each partial result can be accumulated at an AB and then sent to SRAM memory for buffering instead of being buffered at the ABs. These partials can be cycled back and forth between SRAM and AB buffer for accumulation with partial results of the subsequent CBSs in the K dimension of the MM computation. However, reducing the AB buffer size increases the on-chip bandwidth requirement as the total IO increases due to partial result tiles being shuffled back and forth across the H-tree.

<pre>Total_IO = IO<sub>weight</sub> + IO<sub>data</sub> + IO<sub>partial</sub>
        = 2*(C + a*C) + a*(C<sup>2</sup> / s<sup>2</sup>) tiles

COMP_t = p*a*s

BW<sub>on_chip</sub> = Total_IO / COMP_t 
         = 2*(C + a*C) + a*(C<sup>2</sup> / s<sup>2</sup>) / p*a*s 
         = 2*R*s + C/s
         = 2*BW<sub>off_chip</sub> + C/s tiles/cycle</pre>


With partial cycling, the required on-chip bandwidth is a sum of the required off-chip bandwidth and an extra C/s term. We can keep the AB buffer memory size low if we make s large. The maximum value of s = sqrt(C), corresponding to a single pod using all C processing elements, will minimize the on-chip memory cost and extra bandwidth required for partial result IO. However, it may not be possible to increase s beyond a certain point. Suppose C = 64 and a fixed off-chip bandwidth of 6 tiles/cycle is available to the user. If R ranges from  1 < R ≤ 2, then s ranges from 3 ≤ s < 6. Although we can organize 64 PEs with s = 8 as a single 8x8 pod, the required off-chip bandwidth of R*8 tiles/cycle is greater than the 6 tiles/cycle available. In addition, if we had used s = 6, the value of R required would be near 1, causing the required on-chip memory to grow significantly. These tradeoffs are captured in the inequalities below:

<pre>
         a ≤ 1/(R-1)
         SZ<sub>on_chip</sub> ≥ C + a*C + a*(C<sup>2</sup> / s<sup>2</sup>) tiles 
         BW<sub>off_chip</sub> ≥ R*s tiles/cycle
         BW<sub>on_chip</sub> ≥ 2*BW<sub>off_chip</sub> + C/s tiles/cycle
</pre>








<a name=cake.CBS></a>
### Constant-bandwidth Shape Blocks


<a name=cake.Block></a>
### CPU Cache Block Sizing

Assume there are 3 components in the CBS block X, Y, and Z and we want to reuse one of the components in local memory during CBS computation. The reused component may be weight, data, or result depending on the location of the current working CBS block in the K-snake schedule.  Assume we are currently working on CBS block i and want to reuse the X component. Furthermore, assume the cache has size S bytes and follows a least-recently-used (LRU) policy. Then, we must size our CBS block such that:
<pre>X + 2(Y + Z) ≤  S</pre> 
The reason for the factor of 2 is as follows. When the next CBS components Y[i+1]  and Z[i+1] are first addressed, the cache entries that address them should replace those that were used for the Y[i] and Z[i]. However, upon completion of CBS block i, some of the cache entries related to X[i] will be the least recently used and will be replaced by components Y[i+1]  and Z[i+1] of block i+1. The factor of 2 allows entries for Y[i] and Z[i] to coexist with entries for X[i], Y[i+1], and Z[i+1]. By the time components Y[i+2] and Z[i+2] of block i+2 are first addressed, the entries for Y[i] and Z[i] will be the least recently used and therefore replaced. This sizing scheme is used to set block sizes mc, kc, and nc in both CAKE and Goto's algorithm.


<a name=cake.packing></a>
## Matrix Packing

Why does it minimize cache operations
Every time you bring something to the cache, you don't bring something
extra. Anything more will be wasted. Occupy space, cause evictions.
Boundary are the things we are bringing in


CAKE performs packing of row-major input matrices A, B, and C before performing MMM. At the end of the MMM, CAKE produces a packed result matrix C that must be unpacked into row-major order and returned to the user. However, if we are not careful, packing and unpacking overhead can be significant. To keep overhead small, we can use multiple cores to perform packing of different blocks of the matrix in parallel. Each block must fit into the local cache of a core and no additional data beyond that block should be brought in. Otherwise, data written to a block by core A could invalidate the cache lines of the current core, leading to evictions.  if  more will be wasted. Occupy space, cause evictions.
Boundary are the things we are bringing in

<a name=installation></a>
## Installation
1) This simulator requires that [Nvidia Matchlib](https://github.com/NVlabs/matchlib) and all its dependencies are installed
2) Clone the simulator repo
3) Build the simulator using the makefile in the root of the project: 
```bash
make all
```

<a name=usage></a>
## Usage

In this section, we go over two examples of using CAKE gemm, namely the C/C++ API and the PyTorch DNN library. 

<a name=usage.C></a>
### C/C++ API

Below is an example of using CAKE to multiple 2 16x16 random single-precision float matrices. This example can also be found in the ```examples``` directory

```cpp
#include "cake.h"
 
int main( int argc, char** argv ) {

	struct timeval start, end;
	double diff_t;

        if(argc < 2) {
            printf("Enter number of threads\n");
            exit(1);
        }

	int M = 16;
	int K = 16;
	int N = 16;

        int p = atoi(argv[1]);
	printf("M = %d, K = %d, N = %d\n", M,K,N);

	double* A = (double*) malloc(M * K * sizeof( double ));
	double* B = (double*) malloc(K * N * sizeof( double ));
	double* C = (double*) calloc(M * N , sizeof( double ));

	// initialize A and B
	rand_init(A, M, K);
	rand_init(B, K, N);

	// run cake dgemm and the correctness checker
	cake_dgemm(A, B, C, M, N, K, p);
	cake_dgemm_checker(A, B, C, N, M, K);

	free(A);
	free(B);
	free(C);

	return 0;
}
```
We can use the ```make``` command to compile the above file. We run the file by passing it an input integer representing the number of cores we want to use:

```
$ make
$ ./cake_dgemm_test.x 2

M = 4, K = 4, N = 4
init time: 0.000001 
m_r = 6, n_r = 8

mc = 6, kc = 6, nc = 12
packing time: 0.000053 
GEMM time: 0.000002 
unpacking time: 0.000000 
0.870970	0.870970
-0.334334	-0.334334
-0.452457	-0.452457
-1.193319	-1.193319
0.624149	0.624149
0.264080	0.264080
-0.490754	-0.490754
-0.271617	-0.271617
0.496171	0.496171
-0.552291	-0.552291
-0.185992	-0.185992
-0.932526	-0.932526
-0.251158	-0.251158
-0.650469	-0.650469
0.417859	0.417859
0.326045	0.326045


CORRECT!
```
<a name=usage.PyTorch></a>
### CAKE PyTorch Library

CAKE can be used in conjunction with PyTorch to run gemm-based neural network layers. We provide a PyTorch c++ extension that can be accessed by ```from cake import *```. In the example below, CAKE is used in the linear layer of a CNN, replacing the traditionally used nn.Linear module. The full example trains this CNN model on the CIFAR-10 dataset and can be found in the ```python``` directory. 

```
        self.model = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 32),
            conv_block(32, 64, stride=2),
            conv_block(64, 64),
            conv_block(64, 64),
            conv_block(64, 128, stride=2),
            conv_block(128, 128),
            conv_block(128, 256),
            conv_block(256, 256),
            nn.AdaptiveAvgPool2d(1)
            )
        #
        # self.classifier = nn.Linear(256, 10)
        self.classifier = cake_linear(256, 10)
```

<a name=ref></a>
## References

[1] Tyler Michael Smith. Theory and Practice of Classical Matrix-Matrix Multiplication for Hierarchical Memory Architectures. UT Austin PhD Thesis, 2017

[2] Kazushige Goto and Robert A. van de Geijn. 2008. Anatomy of high-performance matrix multiplication. ACM Trans. Math. Softw. 34, 3, Article 12 (May 2008), 25 pages. DOI:https://doi.org/10.1145/1356052.1356053
