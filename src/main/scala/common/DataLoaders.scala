package common  

import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD

// Shared data types already defined in DataTypes.scala
// We'll import them

object DataLoaders {
  
  /**
   * Load sparse matrix from Matrix Market format (.mtx)
   * Returns: (RDD[COOEntry], numRows, numCols, numNonZeros)
   */
  def loadSparseMatrixCOO(sc: SparkContext, filename: String): (RDD[COOEntry], Int, Int, Long) = {
    val lines = sc.textFile(filename)
    
    // Parse header to get dimensions
    val header = lines.filter(line => !line.startsWith("%")).first()
    val dims = header.split("\\s+")
    val numRows = dims(0).toInt
    val numCols = dims(1).toInt
    
    // Parse data lines into COO format
    val cooRDD = lines
      .filter(line => !line.startsWith("%"))
      .zipWithIndex()
      .filter { case (_, idx) => idx > 0 }
      .map { case (line, _) =>
        val parts = line.trim.split("\\s+")
        COOEntry(
          row = parts(0).toInt - 1,
          col = parts(1).toInt - 1,
          value = parts(2).toDouble
        )
      }
    
    val numNonZeros = cooRDD.count()
    
    println(s"Loaded sparse matrix: $numRows x $numCols with $numNonZeros non-zeros")
    
    (cooRDD, numRows, numCols, numNonZeros)
  }
  
  /**
   * Load dense vector from custom text format
   */
  def loadDenseVector(sc: SparkContext, filename: String): (Array[Double], Int) = {
    val lines = sc.textFile(filename).collect()
    
    val size = lines(0).toInt
    val values = lines.drop(1).map(_.toDouble)
    
    println(s"Loaded dense vector: size = $size")
    
    (values, size)
  }
  
  /**
   * Load sparse vector from custom text format
   */
  def loadSparseVector(sc: SparkContext, filename: String): (RDD[SparseVectorEntry], Int, Int) = {
    val lines = sc.textFile(filename)
    
    val header = lines.first()
    val dims = header.split("\\s+")
    val size = dims(0).toInt
    val numNonZeros = dims(1).toInt
    
    val sparseVecRDD = lines
      .zipWithIndex()
      .filter { case (_, idx) => idx > 0 }
      .map { case (line, _) =>
        val parts = line.trim.split("\\s+")
        SparseVectorEntry(
          index = parts(0).toInt,
          value = parts(1).toDouble
        )
      }
    
    println(s"Loaded sparse vector: size = $size with $numNonZeros non-zeros")
    
    (sparseVecRDD, size, numNonZeros)
  }
  
  /**
   * Load dense matrix from custom text format
   */
  def loadDenseMatrix(sc: SparkContext, filename: String): (RDD[(Int, Array[Double])], Int, Int) = {
    val lines = sc.textFile(filename)
    
    val header = lines.first()
    val dims = header.split("\\s+")
    val numRows = dims(0).toInt
    val numCols = dims(1).toInt
    
    val denseMatrixRDD = lines
      .zipWithIndex()
      .filter { case (_, idx) => idx > 0 }
      .map { case (line, idx) =>
        val values = line.trim.split("\\s+").map(_.toDouble)
        ((idx - 1).toInt, values)
      }
    
    println(s"Loaded dense matrix: $numRows x $numCols")
    
    (denseMatrixRDD, numRows, numCols)
  }
  
  /**
   * Display a sample of the COO RDD for visualization
   */
  def displayCOOSample(cooRDD: RDD[COOEntry], sampleSize: Int = 10): Unit = {
    println(s"\n=== COO Format Sample (first $sampleSize entries) ===")
    println("Format: COOEntry(row, col, value)")
    
    cooRDD.take(sampleSize).foreach { entry =>
      println(f"  COOEntry(${entry.row}, ${entry.col}, ${entry.value}%.6f)")
    }
  }
  
  /**
   * Get statistics about the sparse matrix
   */
  def getSparseMatrixStats(cooRDD: RDD[COOEntry], numRows: Int, numCols: Int): Unit = {
    val numNonZeros = cooRDD.count()
    val totalElements = numRows.toLong * numCols.toLong
    val sparsity = (numNonZeros.toDouble / totalElements.toDouble) * 100
    
    println(s"\n=== Sparse Matrix Statistics ===")
    println(f"Dimensions: $numRows x $numCols")
    println(f"Total elements: $totalElements")
    println(f"Non-zero elements: $numNonZeros")
    println(f"Sparsity: $sparsity%.2f%%")
    println(f"Memory saved vs dense: ${100 - sparsity}%.2f%%")
  }
}