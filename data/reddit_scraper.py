import praw
from praw.exceptions import RedditAPIException, InvalidURL
import os
from dotenv import load_dotenv

def authenticate_reddit():
    """
    Authenticates a reddit instance in PRAW.

    Authenticates a reddit instance using 
    information and keys from a .env file.
    """
    client_id = os.getenv("client_id")
    client_secret = os.getenv("client_secret")
    reddit_instance = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent="test_bot"
        ,ratelimit_seconds=600
    )
    # TODO: in authenticate_reddit() add error handling 
    # to failed reddit connections
    print(f'Logged in as user: {reddit_instance.user.me()}')
    return reddit_instance


def get_post(reddit_instance, url):
    try:
        submission = reddit_instance.submission(url=url)
    except InvalidURL:
        return {"error": "invalid url"}
    except RedditAPIException:
        return {"error": "reddit api"}
    except Exception as e:
        return {"error": f"{e}"}
    
    return submission


def get_comments(submission):
    """
    Takes a PRAW reddit instance and a reddit post url
    and returns a list of 5 top level comments.
    """
    title = submission.title
    post_text = submission.selftext

    if not post_text:
        full_title = title.replace("\n", "")
    else:
        full_title = (title + post_text).replace("\n", "")

    with open("data/corpus_v1.txt", "a") as f:
        f.write(full_title + "\n")

        submission.comments.replace_more(limit=None)
        for comment in submission.comments.list():
            
            comment_body = comment.body
            comment_body = comment_body.replace("\n", "")
            
            f.write(comment_body + "\n")


if __name__ == "__main__":
    load_dotenv()
    reddit_instance = authenticate_reddit()

    submission = get_post(
        reddit_instance=reddit_instance,
        url=""
    )
    get_comments(submission=submission)
