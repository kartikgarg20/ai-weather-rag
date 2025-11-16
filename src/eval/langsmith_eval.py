"""LangSmith evaluation and tracing."""
from typing import List, Dict, Any, Optional
from langsmith import Client, run_on_dataset
from langsmith.schemas import Example, ExampleBase
from src.app.graph import run_pipeline
from src.cfg.setting import get_settings
import logging

logger = logging.getLogger(__name__)


class EvaluationDataset:
    """Manage evaluation datasets for LangSmith."""
    
    # Sample test cases for evaluation
    TEST_CASES = [
        {
            "query": "What's the weather like in London today?",
            "expected_contains": ["London", "temperature", "weather"],
            "category": "weather",
        },
        {
            "query": "Tell me about the weather forecast for New York",
            "expected_contains": ["New York", "forecast", "temperature"],
            "category": "weather",
        },
        {
            "query": "Can you tell me about the content in the PDF?",
            "expected_contains": ["document", "knowledge", "content"],
            "category": "knowledge",
        },
        {
            "query": "What information is available in the knowledge base?",
            "expected_contains": ["knowledge", "document", "information"],
            "category": "knowledge",
        },
        {
            "query": "Hello, how are you today?",
            "expected_contains": ["hello", "help", "question"],
            "category": "general",
        },
    ]
    
    def __init__(self):
        """Initialize evaluation dataset."""
        self.settings = get_settings()
        self.client = None
        
        if self.settings.LANGSMITH_API_KEY:
            try:
                self.client = Client(
                    api_key=self.settings.LANGSMITH_API_KEY,
                    api_url=self.settings.LANGSMITH_ENDPOINT,
                )
                logger.info("Initialized LangSmith client")
            except Exception as e:
                logger.warning(f"Failed to initialize LangSmith client: {e}")
    
    def create_dataset(self, dataset_name: str = "weather_ai_test") -> Optional[str]:
        """Create evaluation dataset in LangSmith."""
        if not self.client:
            logger.warning("LangSmith client not available")
            return None
        
        try:
            # Create dataset
            dataset = self.client.create_dataset(
                dataset_name=dataset_name,
                description="Test dataset for Weather AI pipeline evaluation",
            )
            logger.info(f"Created dataset: {dataset.name}")
            
            # Add test cases
            for test_case in self.TEST_CASES:
                self.client.create_example(
                    inputs={"query": test_case["query"]},
                    outputs={"category": test_case["category"]},
                    metadata={
                        "expected_contains": test_case["expected_contains"],
                        "category": test_case["category"],
                    },
                    dataset_id=dataset.id,
                )
            
            logger.info(f"Added {len(self.TEST_CASES)} test cases to dataset")
            return dataset.id
        
        except Exception as e:
            logger.error(f"Error creating dataset: {e}")
            return None
    
    def get_or_create_dataset(self, dataset_name: str = "weather_ai_test") -> Optional[str]:
        """Get existing dataset or create new one."""
        if not self.client:
            logger.warning("LangSmith client not available")
            return None
        
        try:
            # Try to get existing dataset
            datasets = self.client.list_datasets(dataset_name=dataset_name)
            for dataset in datasets:
                if dataset.name == dataset_name:
                    logger.info(f"Using existing dataset: {dataset_name}")
                    return dataset.id
            
            # Create new dataset if not found
            return self.create_dataset(dataset_name)
        
        except Exception as e:
            logger.error(f"Error getting/creating dataset: {e}")
            return None


class PipelineEvaluator:
    """Evaluate pipeline performance using LangSmith."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.settings = get_settings()
        self.dataset = EvaluationDataset()
        self.results: List[Dict[str, Any]] = []
    
    def evaluate_response(self, query: str, response: str, expected_category: str) -> Dict[str, Any]:
        """Evaluate a single response."""
        evaluation = {
            "query": query,
            "response": response,
            "expected_category": expected_category,
            "response_length": len(response),
            "has_response": bool(response) and len(response) > 0,
            "timestamp": None,
        }
        
        # Check if response contains expected keywords
        query_lower = query.lower()
        response_lower = response.lower()
        
        if expected_category == "weather":
            evaluation["is_weather_response"] = any(
                keyword in response_lower 
                for keyword in ["temperature", "weather", "celsius", "forecast"]
            )
        elif expected_category == "knowledge":
            evaluation["is_knowledge_response"] = any(
                keyword in response_lower 
                for keyword in ["document", "source", "page", "knowledge"]
            )
        else:
            evaluation["is_appropriate_response"] = len(response) > 10
        
        return evaluation
    
    def run_evaluation(self, num_samples: int = 5) -> Dict[str, Any]:
        """Run evaluation on sample queries."""
        logger.info(f"Starting evaluation on {num_samples} samples")
        
        evaluation_results = {
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "average_response_length": 0,
            "average_processing_time": 0,
            "category_results": {},
            "detailed_results": [],
        }
        
        # Run evaluation on test cases
        for i, test_case in enumerate(EvaluationDataset.TEST_CASES[:num_samples]):
            try:
                query = test_case["query"]
                expected_category = test_case["category"]
                
                logger.info(f"Evaluating query {i+1}/{num_samples}: {query[:50]}...")
                
                # Run pipeline
                state = run_pipeline(query)
                
                # Evaluate response
                eval_result = self.evaluate_response(
                    query,
                    state.llm_response or "",
                    expected_category,
                )
                eval_result["processing_time"] = state.processing_time
                eval_result["error"] = state.error
                
                evaluation_results["detailed_results"].append(eval_result)
                
                if not state.error:
                    evaluation_results["successful_queries"] += 1
                    evaluation_results["average_response_length"] += eval_result["response_length"]
                    evaluation_results["average_processing_time"] += state.processing_time
                else:
                    evaluation_results["failed_queries"] += 1
                
                # Track by category
                if expected_category not in evaluation_results["category_results"]:
                    evaluation_results["category_results"][expected_category] = {
                        "total": 0,
                        "successful": 0,
                        "average_time": 0,
                    }
                
                evaluation_results["category_results"][expected_category]["total"] += 1
                if not state.error:
                    evaluation_results["category_results"][expected_category]["successful"] += 1
                    evaluation_results["category_results"][expected_category]["average_time"] += state.processing_time
                
                evaluation_results["total_queries"] += 1
                
            except Exception as e:
                logger.error(f"Error evaluating query: {e}")
                evaluation_results["failed_queries"] += 1
                evaluation_results["total_queries"] += 1
        
        # Calculate averages
        if evaluation_results["successful_queries"] > 0:
            evaluation_results["average_response_length"] /= evaluation_results["successful_queries"]
            evaluation_results["average_processing_time"] /= evaluation_results["successful_queries"]
        
        # Calculate category averages
        for category in evaluation_results["category_results"]:
            if evaluation_results["category_results"][category]["successful"] > 0:
                evaluation_results["category_results"][category]["average_time"] /= \
                    evaluation_results["category_results"][category]["successful"]
        
        logger.info(f"Evaluation completed. Results: {evaluation_results}")
        self.results = evaluation_results["detailed_results"]
        
        return evaluation_results
    
    def print_results(self, results: Dict[str, Any]) -> None:
        """Print evaluation results."""
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"\nTotal Queries: {results['total_queries']}")
        print(f"Successful: {results['successful_queries']}")
        print(f"Failed: {results['failed_queries']}")
        print(f"Success Rate: {(results['successful_queries']/results['total_queries']*100):.1f}%")
        print(f"\nAverage Response Length: {results['average_response_length']:.0f} characters")
        print(f"Average Processing Time: {results['average_processing_time']:.2f} seconds")
        
        print("\n" + "-"*60)
        print("RESULTS BY CATEGORY")
        print("-"*60)
        for category, cat_results in results['category_results'].items():
            success_rate = (cat_results['successful'] / cat_results['total'] * 100) if cat_results['total'] > 0 else 0
            print(f"\n{category.upper()}:")
            print(f"  Total: {cat_results['total']}")
            print(f"  Successful: {cat_results['successful']}")
            print(f"  Success Rate: {success_rate:.1f}%")
            print(f"  Average Time: {cat_results['average_time']:.2f}s")
        
        print("\n" + "-"*60)
        print("DETAILED RESULTS")
        print("-"*60)
        for i, result in enumerate(results['detailed_results'], 1):
            print(f"\n[Query {i}] {result['query'][:60]}...")
            print(f"  Response Length: {result['response_length']}")
            print(f"  Processing Time: {result['processing_time']:.2f}s")
            if result['error']:
                print(f"  Error: {result['error']}")
            else:
                print(f"  Status: ✓ Success")
        
        print("\n" + "="*60)


def run_langsmith_evaluation(num_samples: int = 5) -> Dict[str, Any]:
    """Run LangSmith evaluation."""
    evaluator = PipelineEvaluator()
    results = evaluator.run_evaluation(num_samples=num_samples)
    evaluator.print_results(results)
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add src to path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    # Run evaluation
    run_langsmith_evaluation(num_samples=5)
