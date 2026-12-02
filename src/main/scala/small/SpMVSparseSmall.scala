package small

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.mllib.linalg.distributed.IndexedRowMatrix
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.sql.functions._
import common.COOEntry
import operations.SpMVSparse   
import adv_data_layouts.{CSRFormat, SpMVCSR}

object SpMVSparseSmall {
  
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("SpMV-Sparse-Small").setMaster("local[*]")
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      println("=" * 70)
      println("SpMV SPARSE - SMALL MATRIX (1000×1000, 70% sparsity)")
      println("=" * 70)
   
      val numRows = 1000
      val numCols = 1000
      val density = 0.3
      val random = new scala.util.Random(42)
      
      val entries = (0 until (numRows * numCols * density).toInt).map { _ =>
        COOEntry(random.nextInt(numRows), random.nextInt(numCols), random.nextDouble() * 10)
      }
      
      val matrix = sc.parallelize(entries)
 
      val sparseVectorData = (0 until numCols).filter(_ % 10 == 0).map(i => (i, 1.0))
      val sparseVector = sc.parallelize(sparseVectorData)
      val denseVector = Array.fill(numCols)(0.0)
      sparseVectorData.foreach { case (i, v) => denseVector(i) = v }
      
      println(f"Matrix: ${numRows}×${numCols}, ${entries.length} non-zeros, 70%% sparsity")
      println(f"Sparse vector: ${sparseVectorData.length} non-zeros (10%% density)")
      println()
      
      // 1. Raw Baseline
      println("1. Raw Baseline (no optimization)...")
      val t1 = System.nanoTime()
      val r1 = matrix.map(e => (e.row, e.value * denseVector(e.col)))
        .reduceByKey(_ + _).count()
      val time1 = (System.nanoTime() - t1) / 1e9
      println(f"   Time: $time1%.4f seconds")
      
 
      println("2. COO (join-based)...")
      val matrixKeyed = matrix.map(e => (e.col, (e.row, e.value)))
      val t2 = System.nanoTime()
      val r2 = matrixKeyed.join(sparseVector)
        .map { case (col, ((row, mVal), vVal)) => (row, mVal * vVal) }
        .reduceByKey(_ + _)
        .count()
      val time2 = (System.nanoTime() - t2) / 1e9
      println(f"   Time: $time2%.4f seconds")
      
      // 3. CSR (local)
      println("3. CSR (local)...")
      val csr = CSRFormat.fromCOO(matrix, numRows, numCols)
      val t3 = System.nanoTime()
      val r3 = SpMVCSR.multiplyLocal(csr, denseVector)
      val time3 = (System.nanoTime() - t3) / 1e9
      println(f"   Time: $time3%.4f seconds")
      
      // 4. Spark DataFrame
      println("4. Spark DataFrame...")
      import spark.implicits._
      val df = matrix.map(e => (e.row, e.col, e.value)).toDF("row", "col", "value")
      val vecDF = sparseVector.toDF("idx", "val")
      val t4 = System.nanoTime()
      val r4 = df.join(vecDF, df("col") === vecDF("idx"))
        .select($"row", ($"value" * $"val").as("prod"))
        .groupBy("row").agg(sum("prod").as("result"))
        .count()
      val time4 = (System.nanoTime() - t4) / 1e9
      println(f"   Time: $time4%.4f seconds")
      
      // 5. MLlib - FIXED
      println("5. MLlib IndexedRowMatrix...")
      val rowsRDD = matrix.map(e => (e.row, (e.col, e.value)))
        .groupByKey()
        .map { case (row, values) =>
          val arr = Array.fill(numCols)(0.0)
          values.foreach { case (col, v) => arr(col) = v }
          org.apache.spark.mllib.linalg.distributed.IndexedRow(row, Vectors.dense(arr))
        }
      val indexedMatrix = new IndexedRowMatrix(rowsRDD)
      
     
      val vectorMatrix = sc.parallelize(denseVector.zipWithIndex.map { case (v, i) =>
        org.apache.spark.mllib.linalg.distributed.IndexedRow(i, Vectors.dense(v))
      })
      val vectorColMatrix = new IndexedRowMatrix(vectorMatrix)
      
      val t5 = System.nanoTime()
      val r5 = indexedMatrix.toBlockMatrix().multiply(vectorColMatrix.toBlockMatrix()).toIndexedRowMatrix().rows.count()
      val time5 = (System.nanoTime() - t5) / 1e9
      println(f"   Time: $time5%.4f seconds")
      
      // Summary
      println()
      println("=" * 70)
      println("RESULTS SUMMARY")
      println("=" * 70)
      println(f"1. Raw Baseline:        $time1%.4f s  (1.00×)")
      println(f"2. COO (join-based):    $time2%.4f s  (${time1/time2}%.2f×)")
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