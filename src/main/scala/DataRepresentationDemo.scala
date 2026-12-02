import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.rdd.RDD
import common._
object DataRepresentationDemo {
  
  def main(args: Array[String]): Unit = {
    println("=" * 60)
    println("PDSS: Data Layout and Representation Demonstration")
    println("=" * 60)
    
    // Initialize Spark
    val conf = new SparkConf()
      .setAppName("DataRepresentationDemo")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
      demonstrateDataRepresentation(sc)
    } finally {
      sc.stop()
    }
  }
  
  def demonstrateDataRepresentation(sc: SparkContext): Unit = {
    
     
    println("\n" + "=" * 60)
    println("PART 1: Sparse Matrix in COO Format")
    println("=" * 60)
    
    val (cooMatrix, numRows, numCols, numNonZeros) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/small/sparse_matrix_small.mtx")
    
 
    DataLoaders.displayCOOSample(cooMatrix, 30)
    
 
    DataLoaders.getSparseMatrixStats(cooMatrix, numRows, numCols)
    
    println("\n" + "=" * 60)
    println("PART 2: RDD Partitioning Information")
    println("=" * 60)
    
    val numPartitions = cooMatrix.getNumPartitions
    println(s"Number of partitions: $numPartitions")
    
     
    val partitionSizes = cooMatrix.mapPartitionsWithIndex { (idx, iter) =>
      Iterator((idx, iter.size))
    }.collect()
    
    println("\nData distribution across partitions:")
    partitionSizes.foreach { case (partitionId, size) =>
      println(f"  Partition $partitionId: $size elements")
    }
    
    println("\n" + "=" * 60)
    println("PART 3: Visual Representation of Matrix")
    println("=" * 60)
    
    visualizeMatrix(cooMatrix, numRows, numCols)
    
 
    println("\n" + "=" * 60)
    println("PART 4: Dense Vector Representation")
    println("=" * 60)
    
    val (denseVec, vecSize) = DataLoaders.loadDenseVector(sc, "data/raw-format/small/dense_vector_small.txt")
    
    println(s"Dense Vector (size=$vecSize):")
    denseVec.take(10).zipWithIndex.foreach { case (value, idx) =>
      println(f"  v[$idx] = $value%.6f")
    }
 
    println("\n" + "=" * 60)
    println("PART 5: Sparse Vector Representation")
    println("=" * 60)
    
    val (sparseVec, sparseVecSize, sparseVecNNZ) = 
      DataLoaders.loadSparseVector(sc, "data/raw-format/small/sparse_vector_small.txt")
    
    println(s"Sparse Vector (size=$sparseVecSize, non-zeros=$sparseVecNNZ):")
    println("Format: SparseVector(index, value)")
    sparseVec.collect().foreach { sv =>
      println(f"  SparseVector(${sv.index}, ${sv.value}%.6f)")
    }
    
 
    println("\n" + "=" * 60)
    println("PART 6: Dense Matrix Representation")
    println("=" * 60)
    
    val (denseMatrix, denseRows, denseCols) = 
      DataLoaders.loadDenseMatrix(sc, "data/raw-format/small/dense_matrix_small.txt")
    
    println(s"Dense Matrix ($denseRows x $denseCols):")
    println("Format: (rowIndex, Array[values])")
    denseMatrix.take(3).foreach { case (rowIdx, values) =>
      println(f"  Row $rowIdx: [${values.take(5).map(v => f"$v%.3f").mkString(", ")}...]")
    }
 
    println("\n" + "=" * 60)
    println("PART 7: Scalability - Large Dataset Statistics")
    println("=" * 60)
    
    val (largeCOO, largeRows, largeCols, largeNNZ) = 
      DataLoaders.loadSparseMatrixCOO(sc, "data/raw-format/large/sparse_matrix_large.mtx")
    
    DataLoaders.getSparseMatrixStats(largeCOO, largeRows, largeCols)
    
    println("\nPartitioning for large dataset:")
    val largeNumPartitions = largeCOO.getNumPartitions
    println(s"Number of partitions: $largeNumPartitions")
    
 
    println("\n" + "=" * 60)
    println("SUMMARY: Data Layout Design Decisions")
    println("=" * 60)
    
    println("""
      |1. FORMAT CHOICE: COO (Coordinate Format)
      |   - Simple representation: (row, col, value) tuples
      |   - Flexible for all operations (SpMV, SpMM)
      |   - Easy to construct and modify
      |   - Natural fit for RDD model
      |
      |2. RDD REPRESENTATION:
      |   - Sparse Matrix: RDD[COOEntry]
      |   - Dense Vector: Array[Double] (small, can broadcast)
      |   - Sparse Vector: RDD[SparseVector]
      |   - Dense Matrix: RDD[(Int, Array[Double])]
      |
      |3. LOADING STRATEGY:
      |   - Distributed file reading using textFile()
      |   - Parallel parsing across workers
      |   - Lazy evaluation (compute on-demand)
      |   - No collect() on large data
      |
      |4. ADVANTAGES FOR OPERATIONS:
      |   - SpMV: Can group by row, join by column
      |   - SpMM: Natural join operations on matching dimensions
      |   - Flexible aggregation using reduceByKey
      |   - Supports all 4 target operations
      |
      |5. MEMORY EFFICIENCY:
      |   - Only store non-zero elements
      |   - Distributed across workers
      |   - Can cache frequently accessed data
      """.stripMargin)
  }
  
 
  def visualizeMatrix(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): Unit = {
 
    val entries = cooRDD.collect()
    
 
    val matrix = Array.ofDim[Double](numRows, numCols)
    entries.foreach { entry =>
      matrix(entry.row)(entry.col) = entry.value
    }
    
    println(s"\nMatrix ($numRows x $numCols) in dense form:")
    println("(showing non-zero elements, '.' for zeros)\n")
    
    for (i <- 0 until numRows) {
      print(f"Row $i: [")
      for (j <- 0 until numCols) {
        if (matrix(i)(j) != 0.0) {
          print(f"${matrix(i)(j)}%6.2f ")
        } else {
          print("   .   ")
        }
      }
      println("]")
    }
    
    println("\nSame matrix in COO format (RDD representation):")
    entries.sortBy(e => (e.row, e.col)).foreach { entry =>
      println(f"  (${entry.row}, ${entry.col}) -> ${entry.value}%.6f")
    }
  }
}