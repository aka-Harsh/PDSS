package operations

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import common.COOEntry

 
object SpMMSparse {
   
  def multiply(
    matrixA: RDD[COOEntry],
    matrixB: RDD[COOEntry],
    numRows: Int,
    innerDim: Int,
    numCols: Int
  ): RDD[COOEntry] = {
    
    // Key A by column index (j) -> (j, (i, val_A))
    val keyedA = matrixA.map { entry =>
      (entry.col, (entry.row, entry.value))
    }
    
    // Key B by row index (j) -> (j, (k, val_B))
    val keyedB = matrixB.map { entry =>
      (entry.row, (entry.col, entry.value))
    }
    
    // Join on common dimension j
    // Result: (j, ((i, val_A), (k, val_B)))
    val joined = keyedA.join(keyedB)
    
    // Compute partial products and key by result position (i,k)
    val partialProducts = joined.map { case (j, ((i, valA), (k, valB))) =>
      ((i, k), valA * valB)
    }
    
    // Aggregate all contributions for each (i,k) position
    val aggregated = partialProducts.reduceByKey(_ + _)
    
    // Filter out near-zero entries and convert to COO format
    val threshold = 1e-10
    aggregated
      .filter { case (_, value) => math.abs(value) > threshold }
      .map { case ((row, col), value) =>
        COOEntry(row, col, value)
      }
  }
  
  
  def multiplyOptimized(
    matrixA: RDD[COOEntry],
    matrixB: RDD[COOEntry],
    numRows: Int,
    innerDim: Int,
    numCols: Int,
    numPartitions: Int = 8
  ): RDD[COOEntry] = {
    
    import org.apache.spark.HashPartitioner
    
    val partitioner = new HashPartitioner(numPartitions)
    
    
    val keyedA = matrixA
      .map(e => (e.col, (e.row, e.value)))
      .partitionBy(partitioner)
    
    
    val keyedB = matrixB
      .map(e => (e.row, (e.col, e.value)))
      .partitionBy(partitioner)
    
   
    val joined = keyedA.join(keyedB)
    
   
    val partialProducts = joined.map { case (j, ((i, valA), (k, valB))) =>
      ((i, k), valA * valB)
    }
    
    val aggregated = partialProducts.reduceByKey(_ + _)
    
    val threshold = 1e-10
    aggregated
      .filter { case (_, value) => math.abs(value) > threshold }
      .map { case ((row, col), value) =>
        COOEntry(row, col, value)
      }
  }
  
   
  def analyzeResult(result: RDD[COOEntry], numRows: Int, numCols: Int): Unit = {
    val nnz = result.count()
    val sparsity = nnz.toDouble / (numRows.toLong * numCols)
    
    println(f"\n=== SpMM Sparse Result Statistics ===")
    println(f"Result dimensions: $numRows × $numCols")
    println(f"Non-zeros: $nnz")
    println(f"Sparsity: ${sparsity * 100}%.4f%%")
    println(f"Density: ${(1 - sparsity) * 100}%.4f%%")
  }
  
  
  def toDenseMatrix(
    result: RDD[COOEntry],
    numRows: Int,
    numCols: Int
  ): Array[Array[Double]] = {
    
    val dense = Array.fill(numRows, numCols)(0.0)
    
    result.collect().foreach { entry =>
      dense(entry.row)(entry.col) = entry.value
    }
    
    dense
  }
}