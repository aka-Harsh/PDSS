package small

import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import common.COOEntry
import operations.{SpMMSparse, RawBaseline, SpMMSparseOptimized}
import adv_data_layouts.{CSRFormat, CSCFormat}

object SpMMSparseSmall {
  
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf().setAppName("SpMM-Sparse-Small").setMaster("local[*]")
    val sc = new SparkContext(conf)
    val spark = SparkSession.builder().config(conf).getOrCreate()
    sc.setLogLevel("ERROR")
    
    try {
      println("=" * 70)
      println("SpMM SPARSE - SMALL MATRIX (1000×1000, 70% sparsity)")
      println("=" * 70)
      
      // Generate two 200×200 sparse matrices with 75% sparsity
      val numRows = 1000
      val numCols = 1000
      val density = 0.3
      val random = new scala.util.Random(42)
      
      val entriesA = (0 until (numRows * numCols * density).toInt).map { _ =>
        COOEntry(random.nextInt(numRows), random.nextInt(numCols), random.nextDouble() * 10)
      }
      
      val entriesB = (0 until (numRows * numCols * density).toInt).map { _ =>
        COOEntry(random.nextInt(numRows), random.nextInt(numCols), random.nextDouble() * 10)
      }
      
      val matrixA = sc.parallelize(entriesA)
      val matrixB = sc.parallelize(entriesB)
      
      println(f"Matrix A: ${numRows}×${numCols}, ${entriesA.length} non-zeros, 70%% sparsity")
      println(f"Matrix B: ${numRows}×${numCols}, ${entriesB.length} non-zeros, 70%% sparsity")
      println()
      
      // 1. Raw Baseline
      println("1. Raw Baseline (no co-partitioning)...")
      val t1 = System.nanoTime()
      val r1 = RawBaseline.rawSpMMSparse(matrixA, matrixB, numRows, numCols, numCols).count()
      val time1 = (System.nanoTime() - t1) / 1e9
      println(f"   Time: $time1%.4f seconds, Result: $r1 non-zeros")
      
      // 2. COO (basic)
      println("2. COO (basic join)...")
      val t2 = System.nanoTime()
      val r2 = SpMMSparse.multiply(matrixA, matrixB, numRows, numCols, numCols).count()
      val time2 = (System.nanoTime() - t2) / 1e9
      println(f"   Time: $time2%.4f seconds, Result: $r2 non-zeros")
      
      // 3. COO (co-partitioned)
      println("3. COO (co-partition)...")
      val t3 = System.nanoTime()
      val r3 = SpMMSparse.multiplyOptimized(matrixA, matrixB, numRows, numCols, numCols, 4).count()
      val time3 = (System.nanoTime() - t3) / 1e9
      println(f"   Time: $time3%.4f seconds, Result: $r3 non-zeros")
      
      // 4. CSR×CSC (local)
      println("4. CSR×CSC (local)...")
      val t4 = System.nanoTime()
      val r4 = SpMMSparseOptimized.multiplyCSR_CSC(matrixA, matrixB, numRows, numCols, numCols).count()
      val time4 = (System.nanoTime() - t4) / 1e9
      println(f"   Time: $time4%.4f seconds, Result: $r4 non-zeros")
      
      // 5. Spark DataFrame
      println("5. Spark DataFrame...")
      import spark.implicits._
      val dfA = matrixA.map(e => (e.row, e.col, e.value)).toDF("i", "j", "a_val")
      val dfB = matrixB.map(e => (e.row, e.col, e.value)).toDF("j", "k", "b_val")
      
      val t5 = System.nanoTime()
      val r5 = dfA.join(dfB, "j")
        .select($"i", $"k", ($"a_val" * $"b_val").as("prod"))
        .groupBy("i", "k").agg(sum("prod").as("value"))
        .count()
      val time5 = (System.nanoTime() - t5) / 1e9
      println(f"   Time: $time5%.4f seconds, Result: $r5 non-zeros")
      
      // Summary
      println()
      println("=" * 70)
      println("RESULTS SUMMARY")
      println("=" * 70)
      println(f"1. Raw Baseline:        $time1%.4f s  (1.00×)")
      println(f"2. COO (basic):         $time2%.4f s  (${time1/time2}%.2f×)")
      println(f"3. COO (co-partition):  $time3%.4f s  (${time1/time3}%.2f×)")
      println(f"4. CSR×CSC (local):     $time4%.4f s  (${time1/time4}%.2f×)")
      println(f"5. Spark DataFrame:     $time5%.4f s  (${time1/time5}%.2f×)")
      println("=" * 70)
      
    } finally {
      spark.stop()
      sc.stop()
    }
  }
}