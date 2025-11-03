"""
OpenAPI LangChain Agent Example

This script demonstrates how to create a LangChain agent that interacts with an API
using an OpenAPI specification, following the hierarchical planning approach.
"""

import os
import yaml
from typing import Any, Dict, List, Optional, Tuple
from langchain_community.agent_toolkits.openapi.spec import reduce_openapi_spec, ReducedOpenAPISpec
from langchain_community.agent_toolkits.openapi import planner
from langchain_community.utilities.requests import RequestsWrapper
from langchain_openai import ChatOpenAI

# IMPORTANT: Set this to True to allow the agent to make actual API requests
# Only use this if you trust the OpenAPI spec and want to make real API calls
ALLOW_DANGEROUS_REQUEST = True


def load_openapi_spec(spec_path: str) -> Tuple[ReducedOpenAPISpec, Dict[str, Any]]:
    """
    Load and reduce an OpenAPI specification from a YAML or JSON file.
    
    Args:
        spec_path: Path to the OpenAPI spec file
        
    Returns:
        Tuple of (reduced OpenAPI spec, raw OpenAPI spec dictionary)
    """
    with open(spec_path, "r") as f:
        raw_spec: Dict[str, Any] = yaml.load(f, Loader=yaml.Loader)
    
    # Reduce the spec to make it more manageable for the LLM
    reduced_spec: ReducedOpenAPISpec = reduce_openapi_spec(raw_spec)
    
    return reduced_spec, raw_spec


def setup_authentication(auth_type: str = "bearer", **kwargs: Any) -> RequestsWrapper:
    """
    Set up authentication headers for API requests.
    
    Args:
        auth_type: Type of authentication ("bearer", "api_key", "oauth")
        **kwargs: Additional authentication parameters
        
    Returns:
        RequestsWrapper with authentication headers
    """
    headers: Dict[str, str] = {}
    
    if auth_type == "bearer":
        # For Bearer token authentication (e.g., OpenAI)
        api_key: Optional[str] = kwargs.get("api_key") or os.getenv("API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"}
    
    elif auth_type == "api_key":
        # For API key in headers
        key_name: str = kwargs.get("key_name", "X-API-Key")
        api_key_val: Optional[str] = kwargs.get("api_key") or os.getenv("API_KEY")
        if api_key_val:
            headers = {key_name: api_key_val}
    
    elif auth_type == "oauth":
        # For OAuth token (e.g., Spotify)
        # You would need to implement OAuth flow or use a library like spotipy
        access_token: Optional[str] = kwargs.get("access_token")
        headers = {"Authorization": f"Bearer {access_token}"}
    
    return RequestsWrapper(headers=headers)


def create_openapi_agent_with_planner(
    openapi_spec: ReducedOpenAPISpec,
    requests_wrapper: RequestsWrapper,
    model_name: str = "gpt-4",
    temperature: float = 0.0
) -> Any:
    """
    Create an OpenAPI agent using the hierarchical planning approach.
    
    The planner is responsible for selecting which endpoints to call,
    and the controller is responsible for how to call them.
    
    Args:
        openapi_spec: Reduced OpenAPI specification
        requests_wrapper: RequestsWrapper with authentication
        model_name: Name of the LLM model to use
        temperature: Temperature setting for the LLM
        
    Returns:
        Configured OpenAPI agent executor
    """
    # Initialize the language model
    llm: ChatOpenAI = ChatOpenAI(model=model_name, temperature=temperature)
    
    # Create the agent with hierarchical planning
    agent: Any = planner.create_openapi_agent(
        openapi_spec,
        requests_wrapper,
        llm,
        allow_dangerous_requests=ALLOW_DANGEROUS_REQUEST,
    )
    
    return agent


def main() -> None:
    """
    Main function to demonstrate the OpenAPI agent.
    """
    # Step 1: Load the OpenAPI spec
    print("Loading OpenAPI specification...")
    spec_path: str = "your_openapi_spec.yaml"  # Replace with your spec file path
    
    try:
        openapi_spec: ReducedOpenAPISpec
        raw_spec: Dict[str, Any]
        openapi_spec, raw_spec = load_openapi_spec(spec_path)
        print(f"✓ Loaded OpenAPI spec from {spec_path}")
    except FileNotFoundError:
        print(f"Error: Could not find spec file at {spec_path}")
        print("Please update the spec_path variable with the correct path to your OpenAPI spec.")
        return
    
    # Step 2: Set up authentication
    print("\nSetting up authentication...")
    auth_type: str = "bearer"  # Change to "api_key" or "oauth" as needed
    
    # For bearer token authentication (e.g., OpenAI API)
    api_key: Optional[str] = os.getenv("OPENAI_API_KEY")  # or your specific API key env var
    requests_wrapper: RequestsWrapper = setup_authentication(auth_type=auth_type, api_key=api_key)
    print(f"✓ Authentication configured ({auth_type})")
    
    # Step 3: Create the agent
    print("\nCreating OpenAPI agent with hierarchical planning...")
    agent: Any = create_openapi_agent_with_planner(
        openapi_spec=openapi_spec,
        requests_wrapper=requests_wrapper,
        model_name="gpt-4",
        temperature=0.0
    )
    print("✓ Agent created successfully")
    
    # Step 4: Invoke the agent with a user query
    print("\n" + "="*60)
    print("Agent is ready! You can now interact with the API.")
    print("="*60 + "\n")
    
    # Example user queries - customize based on your API
    user_queries: List[str] = [
        "List the available endpoints",
        "Get information about the first resource",
        # Add more queries specific to your API
    ]
    
    # Execute a query
    user_query: str = user_queries[0]  # Change index or provide custom query
    print(f"User Query: {user_query}\n")
    
    try:
        result: Any = agent.invoke(user_query)
        print(f"\nAgent Response:\n{result}")
    except Exception as e:
        print(f"Error executing query: {e}")
        print("\nMake sure:")
        print("1. Your API key is set correctly")
        print("2. The OpenAPI spec is valid")
        print("3. ALLOW_DANGEROUS_REQUEST is set to True")
        print("4. Your query matches the available endpoints")


# Alternative example for Spotify API
def spotify_example() -> None:
    """
    Example specifically for Spotify API with OAuth authentication.
    """
    import spotipy.util as util
    
    # Load Spotify OpenAPI spec
    spec_path: str = "spotify_openapi.yaml"
    openapi_spec: ReducedOpenAPISpec
    raw_spec: Dict[str, Any]
    openapi_spec, raw_spec = load_openapi_spec(spec_path)
    
    # Set up Spotify OAuth
    def construct_spotify_auth_headers(raw_spec: Dict[str, Any]) -> Dict[str, str]:
        scopes: List[str] = list(
            raw_spec["components"]["securitySchemes"]["oauth_2_0"]["flows"][
                "authorizationCode"
            ]["scopes"].keys()
        )
        access_token: Optional[str] = util.prompt_for_user_token(scope=",".join(scopes))
        return {"Authorization": f"Bearer {access_token}"}
    
    headers: Dict[str, str] = construct_spotify_auth_headers(raw_spec)
    requests_wrapper: RequestsWrapper = RequestsWrapper(headers=headers)
    
    # Create agent
    llm: ChatOpenAI = ChatOpenAI(model="gpt-4", temperature=0.0)
    spotify_agent: Any = planner.create_openapi_agent(
        openapi_spec,
        requests_wrapper,
        llm,
        allow_dangerous_requests=ALLOW_DANGEROUS_REQUEST,
    )
    
    # Example queries
    user_query: str = "make me a playlist with the first song from kind of blue. call it machine blues."
    result: Any = spotify_agent.invoke(user_query)
    print(result)


# Alternative example for OpenAI API
def openai_example() -> None:
    """
    Example specifically for OpenAI API.
    """
    # Load OpenAI OpenAPI spec
    spec_path: str = "openai_openapi.yaml"
    openapi_spec: ReducedOpenAPISpec
    raw_spec: Dict[str, Any]
    openapi_spec, raw_spec = load_openapi_spec(spec_path)
    
    # Set up OpenAI authentication
    headers: Dict[str, str] = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"}
    requests_wrapper: RequestsWrapper = RequestsWrapper(headers=headers)
    
    # Create agent
    llm: ChatOpenAI = ChatOpenAI(model="gpt-4", temperature=0.25)
    openai_agent: Any = planner.create_openapi_agent(
        openapi_spec,
        requests_wrapper,
        llm,
        allow_dangerous_requests=ALLOW_DANGEROUS_REQUEST,
    )
    
    # Example query
    user_query: str = "generate a short piece of advice"
    result: Any = openai_agent.invoke(user_query)
    print(result)


if __name__ == "__main__":
    # Run the main example
    main()
    
    # Uncomment to run specific examples:
    # spotify_example()
    # openai_example()
