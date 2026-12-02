package small

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.mllib.linalg.distributed.IndexedRowMatrix
import org.apache.spark.mllib.linalg.{Vectors, Matrices, DenseVector => MLlibDenseVector}
import org.apache.spark.sql.functions._
import common.COOEntry
import operations.{SpMVDense, RawBaseline}
import adv_data_layouts.{CSRFormat, SpMVCSR}

object SpMVDenseSmall {
  
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("SpMV-Dense-Small").setMaster("local[*]")
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      println("=" * 70)
      println("SpMV DENSE - SMALL MATRIX (1000×1000, 70% sparsity)")
      println("=" * 70)
      
      val numRows = 1000
      val numCols = 1000
      val density = 0.3
      val random = new scala.util.Random(42)
      
      val entries = (0 until (numRows * numCols * density).toInt).map { _ =>
        COOEntry(random.nextInt(numRows), random.nextInt(numCols), random.nextDouble() * 10)
      }
      
      val matrix = sc.parallelize(entries)
      val vector = Array.fill(numCols)(1.0)
      
      println(f"Matrix: ${numRows}×${numCols}, ${entries.length} non-zeros, ${(1-density)*100}%.0f%% sparsity")
      println()
      
      // 1. Raw Baseline (no optimization)
      println("1. Raw Baseline (no broadcast, no optimization)...")
      val t1 = System.nanoTime()
      val r1 = RawBaseline.rawSpMV(matrix, vector, sc).count()
      val time1 = (System.nanoTime() - t1) / 1e9
      println(f"   Time: $time1%.4f seconds")
      
      // 2. COO with broadcast
      println("2. COO (broadcast)...")
      val t2 = System.nanoTime()
      val r2 = SpMVDense.multiply(matrix, vector, sc).count()
      val time2 = (System.nanoTime() - t2) / 1e9
      println(f"   Time: $time2%.4f seconds")
      
      // 3. CSR (local)
      println("3. CSR (local)...")
      val csr = CSRFormat.fromCOO(matrix, numRows, numCols)
      val t3 = System.nanoTime()
      val r3 = SpMVCSR.multiplyLocal(csr, vector)
      val time3 = (System.nanoTime() - t3) / 1e9
      println(f"   Time: $time3%.4f seconds")
      
      // 4. Spark DataFrame
      println("4. Spark DataFrame...")
      import spark.implicits._
      val df = matrix.map(e => (e.row, e.col, e.value)).toDF("row", "col", "value")
      val vecDF = sc.parallelize(vector.zipWithIndex.map(_.swap)).toDF("idx", "val")
      val t4 = System.nanoTime()
      val r4 = df.join(vecDF, df("col") === vecDF("idx"))
        .select($"row", ($"value" * $"val").as("prod"))
        .groupBy("row").agg(sum("prod").as("result"))
        .count()
      val time4 = (System.nanoTime() - t4) / 1e9
      println(f"   Time: $time4%.4f seconds")
      
      // 5. MLlib IndexedRowMatrix
      println("5. MLlib IndexedRowMatrix...")
      val rowsRDD = matrix.map(e => (e.row, (e.col, e.value)))
        .groupByKey()
        .map { case (row, values) =>
          val arr = Array.fill(numCols)(0.0)
          values.foreach { case (col, v) => arr(col) = v }
          org.apache.spark.mllib.linalg.distributed.IndexedRow(row, Vectors.dense(arr))
        }
      val indexedMatrix = new IndexedRowMatrix(rowsRDD)
      // Convert vector to column matrix for MLlib
      val vectorAsMatrix = Matrices.dense(numCols, 1, vector)
      val t5 = System.nanoTime()
      val r5 = indexedMatrix.multiply(vectorAsMatrix).rows.count()
      val time5 = (System.nanoTime() - t5) / 1e9
      println(f"   Time: $time5%.4f seconds")
      
      // Summary
      println()
      println("=" * 70)
      println("RESULTS SUMMARY")
      println("=" * 70)
      println(f"1. Raw Baseline:        $time1%.4f s  (1.00×)")
      println(f"2. COO (broadcast):     $time2%.4f s  (${time1/time2}%.2f×)")
      println(f"3. CSR (local):         $time3%.4f s  (${time1/time3}%.2f×)")
      println(f"4. Spark DataFrame:     $time4%.4f s  (${time1/time4}%.2f×)")
      println(f"5. MLlib:               $time5%.4f s  (${time1/time5}%.2f×)")
      println("=" * 70)
      
    } finally {
      spark.stop()
      sc.stop()
    }
  }
}