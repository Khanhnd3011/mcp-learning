import asyncio
from mcp.server.fastmcp import FastMCP, Context
from mcp.types import SamplingMessage, TextContent
from pydantic import Field
from mcp.server.fastmcp.prompts import base

mcp = FastMCP("DocumentMCP", log_level="ERROR")


docs = {
    "deposition.md": "This deposition covers the testimony of Angela Smith, P.E.",
    "report.pdf": "The report details the state of a 20m condenser tower.",
    "financials.docx": """ Making the time to manage your finances is a part of what it takes to run a profitable business. At a minimum, there are three basic financial documents that you can’t ignore – your balance sheet, profit and loss statement and cash flow statement. By keeping these three statements up-to-date and within reach, you’ll always have a strong sense of the financial health of your business.

According to SCORE mentor and retired CPA Frank Curtis, “These financial statements are the keys to understanding any business. In a very precise way, you can determine if your business is growing and succeeding or failing.”

Balance Sheet
Your balance sheet is a snapshot of your business’ financials at any given moment and shows you if you’re in the red or the black. This financial statement lists your business’ assets, liabilities and equity. These elements together give you your company’s net worth.

Profit and Loss Statement
Your profit and loss statement, or P&L, is your income statement. A P&L summarizes your business’ revenues and expenses during a period of time – usually by fiscal quarter and year. This is the financial statement you’ll use to understand how your revenues and costs impact your profitability.

Cash Flow Statement
Your cash flow statement shows your sources of incoming and outgoing cash over a period of time. Cash flow documents are helpful when assessing performance trends and other aspects of your business that wouldn’t be as evident if you were evaluating your business only on the basis of the balance sheet or P&L.

Running a business without regularly reviewing these three financial statements is the equivalent of driving a car blindfolded. Together, these documents give you the state of your business’ financial health. Without that information, you have no basis for making fact-based strategic decisions for your business.

“If you review your company balance sheet, you can learn how much cash you have on hand, how much you owe, and how much equity you have in the business. Your annual profit and loss statement will tell you if you have made a profit and how much. It will also assist you in preparing your income tax return,” explains Curtis. “Good financial statements are essential if you need additional funding for your business. Any lender will require these documents before providing additional funds.”

Setting up and maintaining your business’ balance sheet, P&L and cash flow statements is easier with the help of someone well-versed in business finance, like a SCORE mentor. A SCORE mentor will help you set up and manage these three critical financial documents so you have a clear understanding of the financial state of your business at any time.""",
    "outlook.pdf": "This document presents the projected future performance of the system.",
    "plan.md": "The plan outlines the steps for the project's implementation.",
    "spec.txt": "These specifications define the technical requirements for the equipment.",
}



# TODO: Write a tool to read a doc
@mcp.tool(
    name="read_doc_contents",
    description="Read the contents of a document and return it as a string."
)
def read_document(
    doc_id: str = Field(description="Id of the document to read")
):
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")
    
    return docs[doc_id]




# TODO: Write a tool to edit a doc
@mcp.tool(
    name="edit_document",
    description="Edit a document by replacing a string in the documents content with a new string."
)
def edit_document(
    doc_id: str = Field(description="Id of the document that will be edited"),
    old_str: str = Field(description="The text to replace. Must match exactly, including whitespace."),
    new_str: str = Field(description="The new text to insert in place of the old text.")
):
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")
    
    docs[doc_id] = docs[doc_id].replace(old_str, new_str)



# TODO: Write a resource to return all doc id's
@mcp.resource(
    "docs://documents",
    mime_type="application/json"
)
def list_docs() -> list[str]:
    return list(docs.keys())

#TODO: Write a tool to summarize the content that call llm to execute - create a prompt then send it to mcp client 
@mcp.tool()
async def summarize(text_to_summarize: str, ctx: Context):
    prompt = f"""
    Please summarize the following text:
    {text_to_summarize}
    """

    result = await ctx.session.create_message(
        messages=[
            SamplingMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=prompt
                )
            )
        ],
        max_tokens=4000,
        system_prompt="You are a helpful research assistant",
    )

    if result.content.type == "text":
        return result.content.text
    else:
        raise ValueError("Sampling failed")


# TODO: Write a resource to return the contents of a particular doc
@mcp.resource(
    "docs://documents/{doc_id}",
    mime_type="text/plain"
)
def fetch_doc(doc_id: str) -> str:
    if doc_id not in docs:
        raise ValueError(f"Doc with id {doc_id} not found")
    return docs[doc_id]



# TODO: Write a prompt to rewrite a doc in markdown format



@mcp.prompt(
    name="format",
    description="Rewrites the contents of the document in Markdown format."
)
def format_document(
    doc_id: str = Field(description="Id of the document to format")
) -> list[base.Message]:
    prompt = f"""
Your goal is to reformat a document to be written with markdown syntax.

The id of the document you need to reformat is:
<document_id>
{doc_id}
</document_id>

Add in headers, bullet points, tables, etc as necessary. Feel free to add in structure.
Use the 'edit_document' tool to edit the document. After the document has been reformatted...
"""

    return [
        base.UserMessage(prompt)
    ]

# TODO: Write a prompt to summarize a doc

#TODO: write logs and progress notification


# Hàm giả lập cho demo log/progress: thay bằng logic thật nếu cần
async def do_research(topic: str) -> list[str]:
    await asyncio.sleep(1)
    return [f"Source A about {topic}", f"Source B about {topic}"]


async def generate_report(sources: list[str]) -> str:
    await asyncio.sleep(1)
    return "Report based on:\n" + "\n".join(f"- {s}" for s in sources)


@mcp.tool(
    name="research",
    description="Research a given topic"
)
async def research(
    topic: str = Field(description="Topic to research"),
    *,
    context: Context
):
    await context.info("About to do research...")
    await context.report_progress(20, 100)
    sources = await do_research(topic)

    await context.info("Writing report...")
    await context.report_progress(70, 100)
    results = await generate_report(sources)

    return results




if __name__ == "__main__":
    mcp.run(transport="stdio")
