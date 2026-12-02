package small

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import common.COOEntry
import operations.{SpMMDense, RawBaseline, SpMMDenseCSR}
import adv_data_layouts.CSRFormat

object SpMMDenseSmall {
  
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("SpMM-Dense-Small").setMaster("local[*]")
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      println("=" * 70)
      println("SpMM DENSE - SMALL MATRIX (1000×1000, 70% sparsity)")
      println("=" * 70)
      
      // Generate 200×200 sparse matrix with 75% sparsity
      val numRows = 1000
      val numCols = 1000
      val numColsB = 10
      val density = 0.3
      val random = new scala.util.Random(42)
      
      val entries = (0 until (numRows * numCols * density).toInt).map { _ =>
        COOEntry(random.nextInt(numRows), random.nextInt(numCols), random.nextDouble() * 10)
      }
      
      val matrix = sc.parallelize(entries)
      val denseMatrix = sc.parallelize((0 until numCols).map(i => (i, Array.fill(numColsB)(1.0))))
      val denseMatrixArray = Array.fill(numCols, numColsB)(1.0)
      
      println(f"Sparse Matrix: ${numRows}×${numCols}, ${entries.length} non-zeros, 70%% sparsity")
      println(f"Dense Matrix: ${numCols}×${numColsB}")
      println()
      
      // 1. Raw Baseline
      println("1. Raw Baseline (no optimization)...")
      val t1 = System.nanoTime()
      val r1 = RawBaseline.rawSpMMDense(matrix, denseMatrix, numColsB).count()
      val time1 = (System.nanoTime() - t1) / 1e9
      println(f"   Time: $time1%.4f seconds, Result: $r1 non-zeros")
      
      // 2. COO (flatMap-join)
      println("2. COO (flatMap-join)...")
      val t2 = System.nanoTime()
      val r2 = SpMMDense.multiply(matrix, denseMatrix, numColsB).count()
      val time2 = (System.nanoTime() - t2) / 1e9
      println(f"   Time: $time2%.4f seconds, Result: $r2 non-zeros")
      
      // 3. CSR (local)
      println("3. CSR (local)...")
      val t3 = System.nanoTime()
      val r3 = SpMMDenseCSR.multiply(matrix, denseMatrixArray, numRows, numCols, numColsB, sc)
      val time3 = (System.nanoTime() - t3) / 1e9
      val nnz3 = r3.map(_.count(_ != 0)).sum
      println(f"   Time: $time3%.4f seconds, Result: $nnz3 non-zeros")
      
      // 4. Spark DataFrame
      println("4. Spark DataFrame...")
      import spark.implicits._
      val df = matrix.map(e => (e.row, e.col, e.value)).toDF("i", "j", "a_val")
      val denseDF = denseMatrix.flatMap { case (row, values) =>
        values.zipWithIndex.map { case (value, k) => (row, k, value) }
      }.toDF("j", "k", "b_val")
      
      val t4 = System.nanoTime()
      val r4 = df.join(denseDF, "j")
        .select($"i", $"k", ($"a_val" * $"b_val").as("prod"))
        .groupBy("i", "k").agg(sum("prod").as("value"))
        .count()
      val time4 = (System.nanoTime() - t4) / 1e9
      println(f"   Time: $time4%.4f seconds, Result: $r4 non-zeros")
      
      // Summary
      println()
      println("=" * 70)
      println("RESULTS SUMMARY")
      println("=" * 70)
      println(f"1. Raw Baseline:        $time1%.4f s  (1.00×)")
      println(f"2. COO (flatMap-join):  $time2%.4f s  (${time1/time2}%.2f×)")
      println(f"3. CSR (local):         $time3%.4f s  (${time1/time3}%.2f×)")
      println(f"4. Spark DataFrame:     $time4%.4f s  (${time1/time4}%.2f×)")
      println("=" * 70)
      
    } finally {
      spark.stop()
      sc.stop()
    }
  }
}