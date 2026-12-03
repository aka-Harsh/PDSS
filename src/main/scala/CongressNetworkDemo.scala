import org.apache.spark.{SparkConf, SparkContext}
import benchmarks.CongressDataLoader
import operations.SpMVDense
import adv_data_layouts.{CSRFormat, SpMVCSR}

object CongressNetworkDemo {
  
  def main(args: Array[String]): Unit = {
    
    println("=" * 70)
    println("CONGRESSIONAL TWITTER NETWORK ANALYSIS")
    println("=" * 70)
    
    val conf = new SparkConf()
      .setAppName("CongressNetwork")
      .setMaster("local[*]")
    
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")
    
    try {
  
      val jsonPath = "data/congress/congress_network_data.json"
      
      val (matrix, numNodes, _, numEdges) = 
        CongressDataLoader.loadCongressNetwork(sc, jsonPath)
      
      val usernames = CongressDataLoader.getUsernames(jsonPath)
      
     
      val influenceVector = CongressDataLoader.createInfluenceVector(numNodes)
      
      println("\n" + "=" * 70)
      println("BENCHMARK: Influence Propagation (SpMV)")
      println("=" * 70)
      
 
      println("\n--- COO Format ---")
      val cooStart = System.nanoTime()
      val cooResult = SpMVDense.multiply(matrix, influenceVector, sc)
      val cooInfluence = SpMVDense.toDenseArray(cooResult, numNodes)
      val cooTime = (System.nanoTime() - cooStart) / 1e9
      println(f"Execution time: $cooTime%.4f seconds")
      
  
      println("\n--- CSR Format ---")
      val csrStart = System.nanoTime()
      val csr = CSRFormat.fromCOO(matrix, numNodes, numNodes)
      val csrInfluence = SpMVCSR.multiplyLocal(csr, influenceVector)
      val csrTime = (System.nanoTime() - csrStart) / 1e9
      println(f"Execution time: $csrTime%.4f seconds")
      println(f"Speedup: ${cooTime / csrTime}%.2fx")
      
 
      println("\n" + "=" * 70)
      println("TOP 10 MOST INFLUENTIAL CONGRESS MEMBERS")
      println("=" * 70)
      
      val topInfluencers = csrInfluence.zipWithIndex
        .sortBy(-_._1)
        .take(10)
      
      println(f"${"Rank"}%5s ${"Influence"}%12s ${"Username"}%-30s")
      println("-" * 70)
      
      topInfluencers.zipWithIndex.foreach { case ((influence, nodeId), rank) =>
        val username = usernames(nodeId)
        println(f"${rank + 1}%5d ${influence}%12.6f $username%-30s")
      }
      
 
      println("\n" + "=" * 70)
      println("PERFORMANCE SUMMARY")
      println("=" * 70)
      println(f"Network: $numNodes nodes, $numEdges edges")
      println(f"COO format: $cooTime%.4f seconds")
      println(f"CSR format: $csrTime%.4f seconds")
      println(f"Speedup: ${cooTime / csrTime}%.2fx")
      println("\n✓ Congressional network analysis complete!")
      
    } finally {
      sc.stop()
    }
  }
}