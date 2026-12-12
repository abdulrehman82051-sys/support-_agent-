
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

client = Client()

dataset_name = "ecommerce-support-tests"


# Create dataset if it doesn't exist
if not client.has_dataset(dataset_name=dataset_name):

    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Customer support evaluation dataset"
    )

    examples = [
        {
            "inputs": {
                "question": "What is your return policy?"
            },
            "outputs": {
                "must_include": "30 days"
            }
        },
        {
            "inputs": {
                "question": "How long does delivery take?"
            },
            "outputs": {
                "must_include": "3-5 business days"
            }
        },
        {
            "inputs": {
                "question": "How can I track my order?"
            },
            "outputs": {
                "must_include": "tracking number"
            }
        },
        {
            "inputs": {
                "question": "Can I cancel my order?"
            },
            "outputs": {
                "must_include": "customer support"
            }
        },
        {
            "inputs": {
                "question": "Do you offer free shipping?"
            },
            "outputs": {
                "must_include": "shipping policy"
            }
        }
    ]

    for example in examples:

        client.create_example(
            inputs=example["inputs"],
            outputs=example["outputs"],
            dataset_id=dataset.id
        )

    print("Dataset created!")

else:
    print("Dataset already exists!")
