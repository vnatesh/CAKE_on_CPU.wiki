Welcome to the CAKE_on_CPU wiki!


This repository contains an implementation of the CAKE algorithm for constant-bandwidth matrix-matrix multiplication (MMM) on CPUs. 

1. [Overview](#overview)
2. [Goto-BLAS Matrix Multiplication](#Goto)
3. [CAKE Matrix Multiplication](#cake)
    1. [Constant-bandwidth Shape Blocks](#cake.CBS)
    2. [CPU Cache Block Sizing](#cake.Block)
4. [Installation](#installation)
5. [Usage](#usage)
    1. [C/C++ Library](#usage.C)
    2. [PyTorch Library](#usage.PyTorch)
10. [Programming Guide](#programming_guide)

3. [Block Framework](#block)
    1. [Block Shaping](#shaping)
    2. [Block Partitioning](#partitioning)
    3. [Block Scheduling](#schedule)
5. [Hardware Modules](#modules)
    1. [Packet Communication](#packet)
    2. [Off-chip Memory](#modules.OFM)


# Constant-bandwidth Shape Matrix Multiplication Simulator Wiki


<a name=overview></a>
## Overview
The Constant-bandwidth Shape (CBS) Matrix Multiplication simulator simulates matrix multiplication on a hierarchy of computing engines. Matrix multiplication occurs between a weight and data input matrix and produces a result matrix. The simulator runs a collection of hardware modules (on and off-chip memory, on-chip H-tree, staging and accumulation buffers, processing engines, etc). The hardware architecture is user configurable as well as the speed, size and shape of the processing engines. Scheduling for each hardware configuration is derived using Constant-bandwidth Shape blocks that are sized to the available computational resources. Users can explore performance of the CBS scheduling algorithm on different hardware designs by varying different architectural parameters.

The simulator is written in SystemC to simulate a network of on-chip processing engines. SystemC allows for accurate simulation timing as well as more fine grained module specific statistics. Experiments with the simulator can be run using the python interface. For detailed documentation on how to use the simulator, see the [usage section](#usage).

Intellectual Points

1) Scheduling blocks are sized and shaped to maximize hardware utilization. The
   blocks are part of a geometry for matrix multiplication that exposes reuse 
   patterns using I/O surfaces
2) A general systematic way of scheduling using CBS blocks for any amount of
   available computing resources.
3) Grouping of processing engines into Pods for increased parallelism and reduced accumulation overhead
4) Local memory sizing analysis. Trade off between on-chip memory size
   and available processing. Our schedule is able to preform with high
   utilization with only linear growth in memory size when
   accommodating a linear increase computing capacity.
5) A hardware-agnostic packet-based approach to implementing
   scheduling blocks.

<a name=tiling_and_mcs></a>
## Tiling and Matrix Computation Space
A **tile** is a data object that a single processing engine operates on and may contain either data (activation), weight or partial results. Unless explicitly stated the all basic simulator operations occur between tiles. The simulator tiles are all 2D, but the simulator can be extended 3D. Tile shape is based on the design of the processing engine, e.g., if the tile is 8x8, the processing engine handles 8x8 tiles. Input weight and activation matrices are made up of non-overlapping tiles and the simulator operates on tiles. This simulator assumes that tiles are square, but non-square tiles are also possible to support. 

The **computation space** for a matrix multiplication is composed of all tile multiplications in the matrix multiplication. Computation space is defined by 3 nested loops over the M, N, K dimensions where partial results are summed over the K dimension. In order to do a full matrix multiplication every point is the space must be computed. The volume of the computation space represents the MAC operations that occur in the nested M, N, K loops and the computation space's surface represents the IO requirements for the computation.

<!--- I think here might be a good place for the MM volume definition being optimal argument --->

<a name=pods></a>
## Computational Resources Organized as Pods
Dividing the on-chip computational resources into pods increases parallelism and simplifies scheduling. A given architecture has Sx x Sy processing arrays. There are many different ways to schedule a computation on the processors. We introduce the pod concept to divide these processing arrays into groups for scheduling. The processing arrays within a pod possess a local routing network to reduce global communication costs. Pods can be any rectangular shape and this flexibility allows them to be used for a variety of architectures. The computation schedule does not depend on the architecture since it can be executed based on the pod's computational bandwidth.

<a name=cake></a>
## CAKE Scheme
A matrix multiplication computation and block partitioning corresponds to the consumption of a rectangular layer cake. A layer-cake (MM computation) is cut into **sections**, each section is divided into **chunks** which are one layer per y-axis. Each chuck is divided into **slices** along the z-axis, and each slice is separated into **pieces** along the x-axis. This cutting scheme corresponds to a partitioning tree. Completing a MM computation is thought of as consuming the cake. We consume the cake bottom-up following a depth-first ordering on the partitioning tree. Minimizing the number of knife cuts corresponds to reducing the off-chip IO. Chunks are separated into pieces which are each given to a person (processing array) to eat.


<a name=block></a>
## Block Framework
A **Computation Block** (CB) is a 3D rectangular prism where a point in the block represents a multiplication between two tiles. We sometimes refer to the computation block as a cube of computation, although the surfaces might not be symmetrical in size. The volume of the block represents the computation space. Each block is defined by 3 pairs of bounding surfaces, which are called components of the block. A CBs computation requires a component IO for each surface pair. Total IO for a sequence of blocks is reduced with inter-block component reuse. Having IO surfaces with different sizes is important when optimizing for surface reuse. Non-symetric IO surfaces allows for maximizing both volume of computation block and IO reuse between computation blocks. The computation space for matrix multiplication between a weight and data matrix is a CB with weight, data, and result IO surfaces pairs. A matrix multiplication block (MM block) is the corresponding computation for a matrix multiplication.

A CB can be made up of many smaller CBs. There are two classes of CBs that a simulator schedule uses. The first is a **Constant-Bandwidth Shape (CBS)** block and it corresponds to a slice in the CAKE scheme. A CBS block in the MM block is a block of computation that the on-chip memory can support without further access to off-chip memory. CBS blocks are shaped to meet on-chip computing bandwidth and off-chip memory bandwidth. The second class of CB is the **Operation Block (OB)** which correspond to pieces in the CAKE scheme. An OB within a CBS block is a block of computation which a single pod can perform with minimum IO. OBs can be computed in parallel on the computing engines. OBs are sized based on the target pod size and available off-chip memory bandwidth. The OB's weight surface has one weight tile for every processing engine within a pod. 

<a name=shaping></a>
### Block Shaping
Each block dimension is referenced by different variables. An MM block has a shape of N_mm x M_mm x K_mm and its tiles are accessed with index variables (X, Y, Z). A CBS block within the MM block has a shape of N_cbs x M_cbs x K_cbs. An operation block in the CBS block has a shape of N_ob x M_ob x K_ob and its tiles are accessed with index variables (x, y, z). 

A larger block is a multiple of its nested smaller blocks. In the case that it is not, the larger block is padded with zeros. Nested blocks indices can be derived from larger block indices, e.g., x can be derived from X using the following modular arithmetic: (X % N_cbs) % N_ob. CBSs are shaped based on the total number of pods, OBs are shaped based on each pods sizing. This property ensures that for any given architecture the CBS is an exact multiple of OBs.

<a name=partitioning></a>
### Block Partitioning
A larger CB is made up of sections of smaller nested CBs. A **section** is a set of nested smaller CBs that share data and partial components. Each section consists of one or more chunks. A **chunk** is a sequence of connected CBs in the K dimension of a section with which partial results are accumulated together. Sections and chunks are defined by their combined weight, data, and partial components.

The section and chunk partitioning scheme is applicable to an MM block with nested CBS blocks. An MM block is made up of a 3D grid of nested CBS blocks that cover the computation space. An MM block is padded with zeros when the dimensions of the MM block are not a multiple of the CBS dimensions. 

<a name=schedule></a>
### Block Scheduling
A **schedule** for a computation block is an ordered sequence of smaller computation blocks that sweep the computation space. The sequence represents the execution order of the smaller blocks. The schedule for the computation defined by an MM block is a sequence of connected CBS blocks that cover the computation space of the matrix multiplication. The schedule for the computation defined by a CBS is dependent on the size and placement of the processing arrays. A single CBS block executes on many processing arrays simultaneously.

In order to maximize the use of off-chip and computational bandwidth, a K-first scheduling algorithm generates the schedule for a given MM block and an associated hardware configuration. A **k-first schedule** is a sequence of computation blocks which sweep the space of a larger computation block by traversing the K dimension first, then the M dimension and lastly the N dimension. 

<!---I think the connected definition needs work, since in theory the schedule could jump around within the region and not have any penalty) --->
The k-first order is analogs to completing connected chunks of CBS blocks, where chunks are connected if they share a data component. Each chunk is exhausted before a new one is started. All chunks within a section are exhausted before the next adjacent section is computed. A weight, data or result component is reused when adjacent blocks in the 3D rectangular prism are computed. Reuse occurs because the two blocks sharing a surface will share an IO component. Larger shared surfaces have larger IO components and therefore have more IO savings between adjacent blocks. The CBS block is shaped to have the result surface be the largest and the weight surface be smallest. The K-first schedule ensures that every pair of blocks in the scheduling order are adjacent and that the maximum number of blocks are adjacent in the result dimension and the minimum in the weight dimension. This is optimal because each CBS block performs the same amount of MACs, but the average IO cost per block will be less if the largest surface is reused.

Scheduling by connecting sequential CBS blocks in the K dimension first completes CBS blocks in chunk-first order and maximizes partial result reuse. Maximizing the partial result reuse minimizes the on and off-chip communication required to shuffle results between blocks. Connecting the M dimension second allows for a small amount of data component reuse between chunks. Similarly connecting the N dimension allows for a small amount of weight component reuse between sections. A data component is larger than a weight component, so the k-first schedule prioritizes the M dimension since it decreases IO by a bigger factor.



<a name=modules></a>
## Hardware Module Overview
The simulator is made of many hardware modules that run in parallel. The Nvidia MatchLib library is used to create connections between the hardware modules. Decisions such as the layout of the processing arrays, bandwidth and shape of memory, etc are controlled by the user.

<a name=packet></a>
### Packet Communication
Packets are used for all communication between hardware modules. The packet format is standardized between modules. Each module has a unique hierarchical address based on its location in the architecture. Modules are connected to a packet switching network that routes packets based on packet headers. Some modules such as [off-chip memory](#modules.OFM) are able to generate new packets while other modules like the [staging buffer](#modules.SB) only need to do packet translation on received packets.

Each packet in the system holds one tile as payload and has the following header structure:
<table>
  <tr>
    <td>X</td>
    <td>Y</td>
    <td>Z</td>
    <td>x</td>
    <td>y</td>
    <td>z</td>
    <td>SB</td>
    <td>SA</td>
    <td>AB chain</td>
    <td>on-chip memory</td>
    <td>src</td>
    <td>dst</td>
    <td>d_type</td>
    <td>bcast</td>
  </tr>
</table>

- The X,Y,Z fields contain the indices of the payload tile in the MM block and they refer to the N, M and K dimensions, respectively. These indices can be used to ensure that completed results go to the correct spot in the final result. 

- The x,y,z fields contain the indices of the payload in the OB and they refer to the N, M and K dimensions, respectively.

-  The SB and SA fields contain the address of the SB and SA that the tile must pass through when being multiplied. This field is set by the on-chip memory controller after the OB is assigned to a pod. 

- The AB chain is a list of AB addresses that determine how the completed result will be accumulated in the AB tree. 
- The on-chip memory field contains the address of the on-chip memory module. This field is used to get the completed result back to memory by the last AB in the packets AB chain. 

- The src and dst fields are the source and destination addresses for the packets current hop. 

- In order to keep track of the type of payload, the d_type field is set to either 0, 1, 2 to denote if the payload is a weight, data or result tile, respectively. 

- The bcast field controls which pods receive the packet. Data packets are used by multiple pods to maximize reuse, the bcast field is set based off the CBS.

<a name=modules.OFM></a>
### Off-chip Memory
The off-chip memory module is a slow external memory such as DRAM that sends and receives packets to and from the on-chip memory. The off-chip memory holds all of the data to be used in the matrix multiplication computation. For each CBS block in the k-first schedule, the off-chip memory controller loops through each tile of the data and weight components of the CBS block and inserts it into the payload of a packet. The controller sets the X, Y, and Z fields in the output packet using the indices of the tile within the full MM block. The dst field is set to the on-chip address and the rest of the fields are left as null. Along with sending packets to on-chip memory, the off-chip memory also stores completed results as they are received from the on-chip memory. The result packet is stored based on the X, Y, and Z values in the header field.

<a name=modules.ONM></a>
### On-chip Memory
On-chip memory is a local memory such as SRAM with a controller that sends and receives packets from other on-chip and off-chip modules. The on-chip memory stores the weight and data component of one CBS block along with completed results that are buffered until the entire CBS block is complete. 

When the on-chip memory receives all of the packets for a CBS block from off-chip, the on-chip memory controller partitions the CBS block into OBs which will be assigned to pods using the placement algorithm. The placement is used by the controller to generate headers for each tile in the CBS block. The controller sets all fields except for the original X, Y, Z fields of the tile.

When the on-chip memory receives a result tile, it stores it in the buffered result component using the x, y, z fields of the packet header.

<a name=modules.SB></a>
### Staging Buffer
A Staging Buffer (SB) is a buffer located near the systolic array. Each SB buffers packets that are addressed to its associated systolic array. Data is sent to the SA when both the weight and data component have arrived. The systolic array address is determined by the packet headers of the tiles. The SB updates the packet dst to be the SA address.

<a name=modules.PA></a>
### Processing Array
Processing arrays (PA) such as systolic arrays (SA) are the on-chip processing arrays used to do tile multiplication. The processing array starts multiplying after it receives a weight and data packet. The result is formed into a packet with the header address being a direct translation from the input weight and data packets. The first AB in the AB chain field is popped from the list and used for the packet dst. The packet's Y header field is set using the header from the weight packet and the X header field is set based on the the data packet. The packets d_type is set to result after multiplication because it is no longer a weight or data packet.

<a name=modules.AB></a>
### Accumulation Buffer
The on-chip accumulation buffers (AB) are arranged into a binary tree structure. They accumulate partial result tiles received from either an processing array or a child AB. When an AB has exhausted a results accumulation, the partial is sent to the next level AB or to on-chip memory if the result is fully accumulated. Each AB translates accumulated packets AB chains to have the next AB popped and set as the dst for the next hop.

<a name=modules.pod></a>
### Pod Network
Pods divide the computation resources in order to support parallel processing. Each pod is made up of one or more SB/PA element pairs and a switching network with a binary tree of ABs. Within a pod, each SB has an associated SA. E.g., SB-2 sends its weights and data to PA-2. Communication is handled by packet switches. The smallest pod is called an elementary pod. For the simulator we assume an elementary pod is 2x2 element pairs. Larger pods can be formed from elementary pods, so all processing elements on chip can be thought of as a large pod (root pod).

The simulators switching network is a collection of switches organized as a H-tree. Each pod has a root switch that is a leaf in the root pod network. In order to resize a pod, the root switch just needs to be reassigned. Assigning the root switch to a higher level increases pod size and assigning to a lower level decreases pod size.

In order to minimize congestion on the switching network, data components are broadcast to multiple pods. Broadcasting to irregular pod placements is handled with a binary string in the packet header. The string is computed based on the destination pods addresses. Each switch in the network has a corresponding bit in the binary string that determines if the switch passes the packet to its children or drops it. The binary string is computed by setting each bit to 1 that corresponds to either a destination or any of the destinations ancestor switches.

<a name=on-chip_memory_shaping_and_sizing></a>
## On-chip Memory Shaping and Sizing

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


<a name=ob_placement></a>
## Operation Block Placement and Accumulation
Each CBS block is a 3D collection of OBs that is sized exactly to the simulator's architecture. Each CBS block has a direct mapping of all its nested OBs onto physical pods. Suppose there is a fixed number of processing arrays organized as pods and we want to map OBs within a CBS block to these pods. A mapping of every OB within a CBS block onto pods is called a **placement**. A placement is selected in order to minimize partial result movement and maximize partial reuse by placing OBs that share the same K value in the same physical region.

The AB tree is used to accumulate partial results. Depending on the architecture configuration, partial results will be spread across multiple pods. Our placement algorithm and schedule for accumulation minimizes the number of levels that a partial results traverses in the AB tree.


<a name=ob_placement.pa></a>
### Placement Algorithm
The CBS block is sized to hardware with Sx*Sy processing elements that are connected via an H-tree. The H-tree leafs contain s x s elementary pods and each interior node contains an AB. A CBS block is a 3D collection (M_cbs/M_ob) x (N_cbs/N_ob) x (K_cbs/K_ob) operation blocks. Every OB within a CBS block must be placed on a different pod for computation. Each pod and AB in the architecture is assigned a label based on its location in the bread-first order of the H-tree (Eytzinger's Method). This allows for simple indexing and computation of ancestor nodes.

The placement algorithm is as follows. Sweep the CBS block in the k-first order and place each OB on a pod according to the depth-first order of the H-tree. A k-first ordering of OBs within a CBS block is used to assign every OB to a pod in ascending pod label order, e.g., the first OB in the k-first ordering is assigned to the pod with the lowest ID, the second OB is assigned to the pod with the second lowest ID and so on. 


<a name=ob_placement.aa></a>
### Accumulation Algorithm
The operation block placement algorithm minimizes the number of hops to the lowest common ancestor for the OBs sharing partial results since the OBs will be assigned to sequential pods in the binary tree ordering. In order to accumulate intra-pod, a sequence of hops for the partial results is calculated using addresses set by the OB placement. For a given OB (piece) within a slice, compute the pairwise lowest common ancestor (LCA) AB with all other OBs in the slice. These ABs form the accumulation path for the OB's results. 

If OBs within a slice are placed on pods with different parent ABs, the OBs within each pod are first locally accumulated in parallel. Since results are accumulated across an entire chunk and the order of accumulation does not effect the completed result, the results are kept within the pod until a chunk is complete. This reduces congestion on the network. When the chunk is complete, the local AB sends its result to its parent AB. This continues until the partial results are sent to the LCA AB. OBs may be accumulated at several AB levels in sequence before finally being accumulated at the LCA AB (root AB). The sequence of AB communication is called AB chaining. The packet header contains the chain of ABs where the payload is accumulated.

<a name =ob_placement.sim_a> </a>
### Simulator Accumulation
The accumulation tree used in the simulator is designed to reduced the steady state communication overhead. The accumulation algorithm described in the previous section works with a general tree accumulation structure. The simulator uses a H-tree with ABs at every node.

Given a 2x2 elementary pod and Sx x Sy processing arrays, assume that a single tile multiplication and accumulation can occur in 1 clock cycles. Assume that an H-tree is connected to all processing arrays and a single lane can move one packet per cycle. A pair of nodes in the H-tree may be connected by multiple-lane branches. OBs are placed in a k-first order and assigned ABs according to an in-order traversal of the AB tree.

The accumulation tree's performance varies depending on its structure and node design. We look at 2 extreme cases for the h-tree accumulation structure. The first is that each branch is a single lane which processes and send on packet per clock cycle. The other cases is that the H-tree is a FAT tree i.e. each branch is multiple lanes wide allowing multiple packets to traverse the branch every clock cycle. Along with the tree structure cases, there are 2 accumulation options for the tree. The first is that there is an AB present at every node of the H-tree. The second option is that there is one AB at the central root node of the H-tree. 

The worst case communication occurs when every OB in the CBS block is part of the same piece. Every partial result must fully traverse the tree in order to be accumulated. The communication overhead in the worst case differs depending on the H-tree structure.

If the H-tree has a single lane on each branch and an AB present at every node, each partial result must pass through lg(n) ABs on the H-tree in order to be fully accumulated. This happens in parallel across all lg(n) levels of the H-tree. Thus, the communication overhead is lg(n) cycles. At steady state, the root AB computes a result tile accumulation every cycle, thereby requires 1 cycle of communication overhead.

If the H-tree has a single-lane on each branch and an AB is present at only the central node, each partial result must traverse all lg(n) levels of the h-tree through a single lane to the central root AB. Each root node can receive packets from both children in parallel, but because there is a single lane, each child of the central root node must wait for n/2 partial results to arrive in sequence. This results in communication over head of lg(n) n/2 cycles. At steady state, the central node AB completes a result tile accumulation every n/2 cycles, giving a communication overhead of n/2 cycles.

If the H-tree is a FAT tree and an AB is present only at the central node, each partial result must traverse all log(n) levels of the h-tree. Since we have a FAT tree, the bandwidth at each level i is 2^{i-1} packets/cycle and multiple partial results can be transmitted in parallel at every level, e.g., the central root branches each have a bw of n/2 packets/cycle. Each partial result can complete a hop in a single clock cycle. This gives a steady state communication overhead of 1 cycle.

By combining result packets at every level, an AB tree with intermediate ABs is able significantly reduce the number of packets that must reach the higher levels. Less total packets reduces the time required for communication and increases system throughput. In order to keep the steady state communication time low when we use a single central root AB, we must increase the H-tree bandwidth by using a structure such as a FAT tree. The central AB becomes a bottleneck in cases where the CBS block contains OBs from multiple pieces because the central AB must keep track of multiple separate results. This is issue does not occur when there are ABs at different levels since the highest level intermediate AB can function as the root node for its children's independent accumulation.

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
The simulator is run using a Python3 interface and SystemC backend. Each simulation is of a single matrix multiplication between a weight and data matrix which can either be random data, or data from numpy arrays. The MM_simulator python interface always requires a computation size as well as the compute engine configuration. The M, N, and K variables refer to the dimensions of the entire matrix multiplication. For example, if the computation is A*B, and A is 128x128 and B is 128x256 then M=128, N = 256, and K = 128 where K is the shared dimension. The processing array is Sx x Sy. In the example above Sx=Sy=4, so there are a total of 16 compute engines. 

<a name=usage.options></a>
### Simulator options
The simulator is run using python with the following syntax:
```python MM_simulator.py [OPTIONS] -d [FILE] -w [FILE]```
The simulator options are:

    Computation definition

        - M NUM
              Use NUM as the size of the M dimension of the computation
        - N NUM
             Use NUM as the size of the N dimension of the computation
        - K NUM
             Use NUM as the size of the K dimension of the computation
        - w FILE
             Use values in FILE as the weight matrix for the MM computation. 
             If no file is given, a random weight matrix will be generated

        - d FILE
             Use values in FILE as the data matrix for the MM computation.
             If no file is given, a random data matrix will be generated

    Architecture definition

        -Sx NUM
            The architecture has NUM computation engines in the x dimension
        -Sy NUM
            The architecture has NUM computation engines in the y dimension
        -R NUM
            The architecture has a DRAM bandwidth of NUM units

    Debug option

        -d
            When the debug flag is set all modules print debug messages

    Cycle timing

<a name=usage.example></a>
### Example
A simulation for a randomly generated matrix multiplication between a 64 x 64 weight matrix and a 64 x 128 data matrix on a 4x4 processor array architecture with DRAM bandwidth of 1.5 units is run using python with the following command:
```
$ python MM_simulator.py -M 64 -N 128 -K 64 --Sx 4 --Sy 4 -R 1.5 

        SystemC 2.3.1-Accellera --- Feb 11 2020 20:15:48
        Copyright (c) 1996-2014 by all Contributors,
        ALL RIGHTS RESERVED
================================
SETTING RANDOM SEED = 1596833726
================================
M = 64, K = 64, N = 128, DRAM bw = 1.5


Info: /OSCI/SystemC: Simulation stopped by user.
TOTAL SIMULATION TIME = 248570
packets sent = 12288
SA compute cycles = 4096
```
The simulator output includes the total number of cycles in the simulation, the number of packets corresponding to tiles in the input matrices, and the number of cycles each compute engine is processing a tile multiplication.

<a name=programming_guide></a>
## Programming Guide

### Off-chip Memory
In the simulator implementation, the off-chip memory consists of a sending and receiving thread. The sending thread sends a CBS blocks from a MM block in order based on a schedule. Each CBS block has a weight and data component that is sent to the on-chip memory by the sending thread. The receiving thread receives completed result packets from on-chip memory and stores them based on the destination address in the packet header.

### On-chip Memory
Similar to the off-chip memory, the on-chip memory is made up of a sending and receiving thread. The receiving thread loads a CBS block from off-chip into the on-chip memory. When the CBS block has been fully received, the thread will partition the CBS block into OBs and assign them to pods. The weight and data component of each OB is further partitioned into packets which are sent to its assigned compute engine using the pod network.

The receiving thread receives completed results and stores them based on the destination in their packet header. Results are buffered in on-chip memory until an entire CBS block has been completed. The buffered CBS block result is then sent to off-chip memory.

### Staging Buffer
The SB consists of a single thread that receives pairs of packets to be multiplied from on-chip memory and sends the pair of packets to a systolic array once both have been buffered.

### Processing Array

### Accumulation Buffer
Each AB module consists of a thread that receives and combines packets from its children every cycle. Every cycle an AB can receive a packet from each of its children and send a accumulated packet to its parent AB or on-chip memory. Depending on the ABs location in the tree it may accumulate packets across multiple cycles, or pass it on after receiving and accumulating two packets. Packets for combined results are generated by translating the header of the two merged results, since the routing information is contained in the incoming packet headers.