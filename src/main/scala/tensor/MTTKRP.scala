package tensor

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
 
object MTTKRP {
  
   
  def computeMode0(
    tensor: RDD[TensorCOO],
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    sc: SparkContext
  ): FactorMatrix = {
     
    val rank = factorB.rank
    require(factorC.rank == rank, "Factor matrices must have same rank")
    
    val bFactorB = sc.broadcast(factorB)
    val bFactorC = sc.broadcast(factorC)
    
    val contributions = tensor.flatMap { entry =>
      val tensorVal = entry.value
      val i = entry.i
      val j = entry.j
      val k = entry.k
      
      (0 until rank).map { r =>
        val contribution = tensorVal * 
                          bFactorB.value.data(j)(r) * 
                          bFactorC.value.data(k)(r)
        ((i, r), contribution)
      }
    }
    
    val aggregated = contributions.reduceByKey(_ + _)
    
    val resultData = Array.fill(factorB.numRows, rank)(0.0)
    
    aggregated.collect().foreach { case ((i, r), value) =>
      resultData(i)(r) = value
    }
    
    FactorMatrix(resultData, factorB.numRows, rank)
  }
  
  def computeMode1(
    tensor: RDD[TensorCOO],
    factorA: FactorMatrix,
    factorC: FactorMatrix,
    sc: SparkContext
  ): FactorMatrix = {
    val rank = factorA.rank
    val bFactorA = sc.broadcast(factorA)
    val bFactorC = sc.broadcast(factorC)
    
    val contributions = tensor.flatMap { entry =>
      (0 until rank).map { r =>
        val contribution = entry.value * 
                          bFactorA.value.data(entry.i)(r) * 
                          bFactorC.value.data(entry.k)(r)
        ((entry.j, r), contribution)
      }
    }
    
    val aggregated = contributions.reduceByKey(_ + _)
    val resultData = Array.fill(factorA.numRows, rank)(0.0)
    
    aggregated.collect().foreach { case ((j, r), value) =>
      resultData(j)(r) = value
    }
    
    FactorMatrix(resultData, factorA.numRows, rank)
  }
  
  def computeMode2(
    tensor: RDD[TensorCOO],
    factorA: FactorMatrix,
    factorB: FactorMatrix,
    sc: SparkContext
  ): FactorMatrix = {
    val rank = factorA.rank
    val bFactorA = sc.broadcast(factorA)
    val bFactorB = sc.broadcast(factorB)
    
    val contributions = tensor.flatMap { entry =>
      (0 until rank).map { r =>
        val contribution = entry.value * 
                          bFactorA.value.data(entry.i)(r) * 
                          bFactorB.value.data(entry.j)(r)
        ((entry.k, r), contribution)
      }
    }
    
    val aggregated = contributions.reduceByKey(_ + _)
    val resultData = Array.fill(factorA.numRows, rank)(0.0)
    
    aggregated.collect().foreach { case ((k, r), value) =>
      resultData(k)(r) = value
    }
    
    FactorMatrix(resultData, factorA.numRows, rank)
  }
  
 
  def computeMode0CSF(
    csf: CSFTensor,
    factorB: FactorMatrix,
    factorC: FactorMatrix
  ): FactorMatrix = {
    
    val rank = factorB.rank
    val dim0 = csf.dimensions._1
    val resultData = Array.fill(dim0, rank)(0.0)
    
    // Iterate through CSF structure hierarchically
    for (i <- 0 until dim0) {
      val mode1Start = csf.mode0Ptr(i)
      val mode1End = csf.mode0Ptr(i + 1)
      
      // Process all fibers for this i
      for (fiberIdx <- mode1Start until mode1End) {
        val j = csf.mode1Idx(fiberIdx)
        val mode2Start = csf.mode1Ptr(fiberIdx)
        val mode2End = csf.mode1Ptr(fiberIdx + 1)
        
        // Process all elements in this fiber
        for (elemIdx <- mode2Start until mode2End) {
          val k = csf.mode2Idx(elemIdx)
          val value = csf.values(elemIdx)
          
          // Update all ranks
          for (r <- 0 until rank) {
            resultData(i)(r) += value * 
                               factorB.data(j)(r) * 
                               factorC.data(k)(r)
          }
        }
      }
    }
    
    FactorMatrix(resultData, dim0, rank)
  }
  
  def computeMode1CSF(
    csf: CSFTensor,
    factorA: FactorMatrix,
    factorC: FactorMatrix
  ): FactorMatrix = {
    
    val rank = factorA.rank
    val dim1 = csf.dimensions._2
    val resultData = Array.fill(dim1, rank)(0.0)
    
    val dim0 = csf.dimensions._1
    
    for (i <- 0 until dim0) {
      val mode1Start = csf.mode0Ptr(i)
      val mode1End = csf.mode0Ptr(i + 1)
      
      for (fiberIdx <- mode1Start until mode1End) {
        val j = csf.mode1Idx(fiberIdx)
        val mode2Start = csf.mode1Ptr(fiberIdx)
        val mode2End = csf.mode1Ptr(fiberIdx + 1)
        
        for (elemIdx <- mode2Start until mode2End) {
          val k = csf.mode2Idx(elemIdx)
          val value = csf.values(elemIdx)
          
          for (r <- 0 until rank) {
            resultData(j)(r) += value * 
                               factorA.data(i)(r) * 
                               factorC.data(k)(r)
          }
        }
      }
    }
    
    FactorMatrix(resultData, dim1, rank)
  }
  
   
  def computeMode2CSF(
    csf: CSFTensor,
    factorA: FactorMatrix,
    factorB: FactorMatrix
  ): FactorMatrix = {
    
    val rank = factorA.rank
    val dim2 = csf.dimensions._3
    val resultData = Array.fill(dim2, rank)(0.0)
    
    val dim0 = csf.dimensions._1
    
    for (i <- 0 until dim0) {
      val mode1Start = csf.mode0Ptr(i)
      val mode1End = csf.mode0Ptr(i + 1)
      
      for (fiberIdx <- mode1Start until mode1End) {
        val j = csf.mode1Idx(fiberIdx)
        val mode2Start = csf.mode1Ptr(fiberIdx)
        val mode2End = csf.mode1Ptr(fiberIdx + 1)
        
        for (elemIdx <- mode2Start until mode2End) {
          val k = csf.mode2Idx(elemIdx)
          val value = csf.values(elemIdx)
          
          for (r <- 0 until rank) {
            resultData(k)(r) += value * 
                               factorA.data(i)(r) * 
                               factorB.data(j)(r)
          }
        }
      }
    }
    
    FactorMatrix(resultData, dim2, rank)
  }
   
  
  def computeMode0Local(
    tensorLocal: Array[TensorCOO],
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    dim0: Int
  ): FactorMatrix = {
    val rank = factorB.rank
    val resultData = Array.fill(dim0, rank)(0.0)
    
    tensorLocal.foreach { entry =>
      val tensorVal = entry.value
      val i = entry.i
      val j = entry.j
      val k = entry.k
      
      for (r <- 0 until rank) {
        resultData(i)(r) += tensorVal * 
                           factorB.data(j)(r) * 
                           factorC.data(k)(r)
      }
    }
    
    FactorMatrix(resultData, dim0, rank)
  }
  
  def computeError(
    tensor: RDD[TensorCOO],
    factorA: FactorMatrix,
    factorB: FactorMatrix,
    factorC: FactorMatrix,
    sc: SparkContext
  ): Double = {
    val bA = sc.broadcast(factorA)
    val bB = sc.broadcast(factorB)
    val bC = sc.broadcast(factorC)
    val rank = factorA.rank
    
    val errors = tensor.map { entry =>
      var reconstructed = 0.0
      for (r <- 0 until rank) {
        reconstructed += bA.value.data(entry.i)(r) * 
                        bB.value.data(entry.j)(r) * 
                        bC.value.data(entry.k)(r)
      }
      
      val error = entry.value - reconstructed
      (error * error, entry.value * entry.value)
    }
    
    val (errorNorm, tensorNorm) = errors.reduce { case ((e1, t1), (e2, t2)) =>
      (e1 + e2, t1 + t2)
    }
    
    math.sqrt(errorNorm / tensorNorm)
  }
  
   
  def computeErrorCSF(
    csf: CSFTensor,
    factorA: FactorMatrix,
    factorB: FactorMatrix,
    factorC: FactorMatrix
  ): Double = {
    
    val rank = factorA.rank
    var errorNorm = 0.0
    var tensorNorm = 0.0
    
    val dim0 = csf.dimensions._1
    
    for (i <- 0 until dim0) {
      val mode1Start = csf.mode0Ptr(i)
      val mode1End = csf.mode0Ptr(i + 1)
      
      for (fiberIdx <- mode1Start until mode1End) {
        val j = csf.mode1Idx(fiberIdx)
        val mode2Start = csf.mode1Ptr(fiberIdx)
        val mode2End = csf.mode1Ptr(fiberIdx + 1)
        
        for (elemIdx <- mode2Start until mode2End) {
          val k = csf.mode2Idx(elemIdx)
          val value = csf.values(elemIdx)
          
          // Reconstruct value
          var reconstructed = 0.0
          for (r <- 0 until rank) {
            reconstructed += factorA.data(i)(r) * 
                            factorB.data(j)(r) * 
                            factorC.data(k)(r)
          }
          
          val error = value - reconstructed
          errorNorm += error * error
          tensorNorm += value * value
        }
      }
    }
    
    math.sqrt(errorNorm / tensorNorm)
  }
}