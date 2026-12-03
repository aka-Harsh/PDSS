package tensor

import org.apache.spark.rdd.RDD

 
case class TensorCOO(i: Int, j: Int, k: Int, value: Double)
 
case class CSFTensor(
  mode0Ptr: Array[Int],       
  mode1Idx: Array[Int],       
  mode1Ptr: Array[Int],       
  mode2Idx: Array[Int],       
  values: Array[Double],     
  dimensions: (Int, Int, Int)  
 
case class FactorMatrix(
  data: Array[Array[Double]], // numRows × rank
  numRows: Int,
  rank: Int
)

object TensorFormats {
  
   
  def cooToCSF(coo: Array[TensorCOO], dims: (Int, Int, Int)): CSFTensor = {
    // Sort by (i, j, k)
    val sorted = coo.sortBy(e => (e.i, e.j, e.k))
    
    val mode0Ptr = new Array[Int](dims._1 + 1)
    val mode1Idx = scala.collection.mutable.ArrayBuffer[Int]()
    val mode1Ptr = scala.collection.mutable.ArrayBuffer[Int](0)
    val mode2Idx = scala.collection.mutable.ArrayBuffer[Int]()
    val values = scala.collection.mutable.ArrayBuffer[Double]()
    
    var currentI = 0
    var currentJ = -1
    var fiberStart = 0
    
    sorted.zipWithIndex.foreach { case (entry, idx) =>
      
      while (currentI < entry.i) {
        currentI += 1
        mode0Ptr(currentI) = mode1Idx.length
      }
      
   
      if (entry.j != currentJ) {
        if (currentJ >= 0) {
          mode1Ptr += mode2Idx.length
        }
        currentJ = entry.j
        mode1Idx += entry.j
      }
      
  
      mode2Idx += entry.k
      values += entry.value
    }
 
    while (currentI < dims._1) {
      currentI += 1
      mode0Ptr(currentI) = mode1Idx.length
    }
    mode1Ptr += mode2Idx.length
    
    CSFTensor(
      mode0Ptr.toArray,
      mode1Idx.toArray,
      mode1Ptr.toArray,
      mode2Idx.toArray,
      values.toArray,
      dims
    )
  }
  
   
  def generateRandomSparseTensor(
    dims: (Int, Int, Int),
    density: Double,
    seed: Long = 42
  ): Array[TensorCOO] = {
    val random = new scala.util.Random(seed)
    val numNonZeros = (dims._1 * dims._2 * dims._3 * density).toInt
    
    (0 until numNonZeros).map { _ =>
      TensorCOO(
        random.nextInt(dims._1),
        random.nextInt(dims._2),
        random.nextInt(dims._3),
        random.nextDouble() * 10
      )
    }.toArray
  }
  
   
  def generateRandomFactorMatrix(
    numRows: Int,
    rank: Int,
    seed: Long = 42
  ): FactorMatrix = {
    val random = new scala.util.Random(seed)
    val data = Array.fill(numRows, rank)(random.nextDouble())
    FactorMatrix(data, numRows, rank)
  }
}