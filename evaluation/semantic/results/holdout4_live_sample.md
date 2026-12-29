# holdout4: proposed live sample (not run)

Drawn with seed 4104 before retrieval. Only Strong evidence would cause a call.

## Valid (48)

| Repository | Question | Default | Semantic |
| --- | --- | --- | --- |
| np | Which environment variables does getOidcProvider look at? | strong | weak |
| node-fs-extra | How does symlinkPaths resolve a relative srcpath? | strong | strong |
| ecommerce-react | How does the shop find products when I type something in the search box? | strong | strong |
| react-shopping-cart | Where does getProducts load data from in production? | strong | strong |
| concurrently | Can all the other commands be stopped as soon as one of them fails? | strong | strong |
| minimatch | What does assertValidPattern reject? | strong | strong |
| concurrently | How does maxProcesses accept a percentage? | none | weak |
| express-rest-boilerplate | How long does a forgotten-password link stay valid? | none | none |
| np | What does verifyRemoteHistoryIsClean compare? | strong | strong |
| np | How does runPublish avoid hanging forever? | strong | weak |
| lint-staged | When one tool fails, are the other running tools stopped too? | none | none |
| path-to-regexp | How does match() decode wildcard values? | strong | strong |
| np | Can I release while I still have uncommitted changes? | strong | strong |
| react-shopping-cart | What happens when I add the same shirt to the cart twice? | none | none |
| jira_clone | How does useQuery treat the cachePolicy option? | strong | strong |
| concurrently | Can a command that crashed be started again automatically? | strong | strong |
| body-parser | What happens when a submitted form has too many fields? | strong | none |
| lint-staged | If the checks fail, do I get my files back the way they were? | none | weak |
| node-fs-extra | Why can't I copy a folder into one of its own subfolders? | none | none |
| kutt | What happens to short links after they expire? | strong | strong |
| node-fs-extra | What happens when I move a folder to a different drive? | strong | none |
| body-parser | What does createStrictSyntaxError do? | strong | strong |
| minimatch | What does it mean if I write several exclamation marks at the start of a pattern? | strong | weak |
| lint-staged | If my project has several config files, which one is used for a file? | none | none |
| express-rest-boilerplate | What happens when someone signs up with an email that is already taken? | none | none |
| takenote | How does useBeforeUnload always call the latest handler? | strong | strong |
| body-parser | Can it read a request that was sent compressed? | strong | strong |
| http-server | How does shouldReturn304 use the etag and modified date? | strong | strong |
| bull | What is the difference when Queue.prototype.pause gets isLocal? | strong | strong |
| path-to-regexp | Is there a limit on how many optional pieces one path can have? | none | none |
| takenote | What gets set up in my GitHub account the first time I sign in? | strong | strong |
| node-fs-extra | What does copyFile do when preserveTimestamps is set? | strong | strong |
| http-server | Can I ask visitors for a username and password before they see the site? | strong | none |
| react-shopping-cart | What does handleCheckout do when the cart is empty? | strong | strong |
| concurrently | How can I type input for just one of the running commands? | strong | strong |
| lint-staged | What does parseConcurrency return for false or invalid numbers? | strong | strong |
| takenote | How often are my notes synced on their own? | none | none |
| http-server | How do I stop the browser from keeping old copies of my files? | none | none |
| ecommerce-react | What does authSaga do on ON_AUTHSTATE_SUCCESS for a new social login? | strong | strong |
| concurrently | How does isSuccess handle successCondition 'first' and 'last'? | strong | strong |
| minimatch | Why does a pattern that begins with a hash sign never match anything? | strong | strong |
| ecommerce-react | Where does a normal customer end up when opening an admin page? | none | none |
| jira_clone | If saving my change to a card fails, does the screen go back to how it was? | none | none |
| react-shopping-cart | How is the total price of everything in my cart worked out? | none | none |
| path-to-regexp | When does stringifyName put quotes around a parameter name? | strong | strong |
| body-parser | How big can a request be if I don't set any limit? | strong | strong |
| minimatch | How does escape treat a leading '!' when windowsPathsNoEscape is on? | strong | strong |
| np | How does it know whether my project uses npm, yarn or pnpm? | strong | strong |

## Unsupported (16)

| Repository | Question | Default | Semantic |
| --- | --- | --- | --- |
| takenote | How does the elevator choose which floor to visit next? | none | none |
| node-fs-extra | How are folders watched so that a callback fires on every change? | none | none |
| http-server | How are earthquake magnitudes estimated from sensor data? | none | none |
| express-rest-boilerplate | Where is the two-factor code checked during sign in? | none | none |
| lint-staged | How is a Slack message sent when the checks fail? | strong | strong |
| jira_clone | How is the burndown chart for a sprint drawn? | none | none |
| path-to-regexp | Where are the query string values after the question mark parsed? | strong | none |
| simple-peer | How does the oven controller keep the temperature steady? | none | none |
| react-shopping-cart | Where do shoppers write product reviews? | none | none |
| bull | How are fingerprints compared to unlock the door? | none | none |
| ecommerce-react | Where are discount coupons applied to the order total? | none | none |
| concurrently | How are commands run on a remote machine over SSH? | none | none |
| lint-staged | How does the thermostat learn when people are home? | none | none |
| bull | How are jobs stored in a PostgreSQL table? | strong | strong |
| react-shopping-cart | How is a poem translated into another language? | none | none |
| http-server | How are PHP scripts executed for a request? | strong | none |

## Wrong repository (16)

| Repository | Question | Default | Semantic |
| --- | --- | --- | --- |
| np | When one tool fails, are the other running tools stopped too? | strong | none |
| kutt | How does getNotesSorter keep favorites first? | none | none |
| express-rest-boilerplate | What happens when I move a folder to a different drive? | none | none |
| takenote | What does createStrictSyntaxError do? | none | none |
| lint-staged | How does the shop find products when I type something in the search box? | none | none |
| bull | If I ask to empty a folder that isn't there, do I get an error? | strong | none |
| concurrently | What happens when I move a folder to a different drive? | none | none |
| react-shopping-cart | What happens when I move a folder to a different drive? | none | none |
| jira_clone | Can I release while I still have uncommitted changes? | strong | none |
| minimatch | How does killSubProcesses work on Windows compared to Unix? | none | none |
| lint-staged | How often are my notes synced on their own? | none | none |
| path-to-regexp | How does getNoteTitle derive a title from text? | none | none |
| minimatch | What if a job running in its own separate process crashes? | none | none |
| react-shopping-cart | How does useBeforeUnload always call the latest handler? | none | none |
| np | Are user passwords saved as plain text? | strong | none |
| minimatch | How does useBeforeUnload always call the latest handler? | none | none |
