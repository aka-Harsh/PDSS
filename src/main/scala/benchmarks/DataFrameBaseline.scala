package benchmarks

import org.apache.spark.sql.{SparkSession, DataFrame}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD
import common.COOEntry

/**
 * DataFrame-based implementations for comparison
 * Uses Spark SQL's high-level API with Catalyst optimizer
 */
object DataFrameBaseline {
  
  /**
   * SpMV using DataFrame API
   * 
   * Strategy:
   * 1. Convert matrix to DataFrame with (row, col, value)
   * 2. Create vector DataFrame with (col, vec_value)
   * 3. Join on column index
   * 4. Multiply and aggregate by row
   */
  def spMVDense(
    matrix: RDD[COOEntry],
    vector: Array[Double],
    spark: SparkSession
  ): Array[Double] = {
    
    import spark.implicits._
    
    // Convert matrix to DataFrame
    val matrixDF = matrix.map(e => (e.row, e.col, e.value))
      .toDF("row", "col", "mat_value")
    
    // Convert vector to DataFrame
    val vectorDF = vector.zipWithIndex
      .map { case (value, idx) => (idx, value) }
      .toSeq
      .toDF("col", "vec_value")
    
    // Join and compute
    val result = matrixDF
      .join(vectorDF, "col")
      .withColumn("product", $"mat_value" * $"vec_value")
      .groupBy("row")
      .agg(sum("product").as("result"))
      .orderBy("row")
      .select("result")
      .as[Double]
      .collect()
    
    result
  }
  
  /**
   * SpMV with sparse vector using DataFrame
   */
  def spMVSparse(
    matrix: RDD[COOEntry],
    sparseVector: RDD[(Int, Double)],
    spark: SparkSession,
    vectorSize: Int
  ): Array[(Int, Double)] = {
    
    import spark.implicits._
    
    // Convert to DataFrames
    val matrixDF = matrix.map(e => (e.row, e.col, e.value))
      .toDF("row", "col", "mat_value")
    
    val vectorDF = sparseVector
      .toDF("col", "vec_value")
    
    // Join and compute
    val result = matrixDF
      .join(vectorDF, "col")
      .withColumn("product", $"mat_value" * $"vec_value")
      .groupBy("row")
      .agg(sum("product").as("result"))
      .orderBy("row")
      .select("row", "result")
      .as[(Int, Double)]
      .collect()
    
    result
  }
  
  /**
   * SpMM (Sparse × Dense) using DataFrame
   * More complex due to matrix-matrix multiplication
   */
  def spMMDense(
    sparseMatrix: RDD[COOEntry],
    denseMatrix: RDD[(Int, Array[Double])],
    numColsB: Int,
    spark: SparkSession
  ): DataFrame = {
    
    import spark.implicits._
    
    // Convert sparse matrix to DataFrame
    val sparseDF = sparseMatrix.map(e => (e.row, e.col, e.value))
      .toDF("a_row", "a_col", "a_value")
    
    // Explode dense matrix into (row, col, value) format
    val denseDF = denseMatrix.flatMap { case (row, values) =>
      values.zipWithIndex.map { case (value, col) =>
        (row, col, value)
      }
    }.toDF("b_row", "b_col", "b_value")
    
    // Join on A.col = B.row, then aggregate
    val result = sparseDF
      .join(denseDF, $"a_col" === $"b_row")
      .withColumn("product", $"a_value" * $"b_value")
      .groupBy($"a_row", $"b_col")
      .agg(sum("product").as("value"))
      .orderBy($"a_row", $"b_col")
    
    result
  }
  
  /**
   * Measure execution time for an operation
   */
  def timeOperation[T](name: String)(operation: => T): (T, Double) = {
    println(s"\nExecuting: $name")
    val start = System.nanoTime()
    val result = operation
    val elapsed = (System.nanoTime() - start) / 1e9
    println(f"Completed in $elapsed%.4f seconds")
    (result, elapsed)
  }
}